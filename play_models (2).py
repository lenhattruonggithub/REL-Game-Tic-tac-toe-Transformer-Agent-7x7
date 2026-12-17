import sys, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from play_caro import CaroEnv, ActorCriticNet, BOARD_SIZE, WIN_LENGTH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# KIEN TRUC 2: Transformer-V2  (transformer.pth)
# Keys: patch_embed.proj/norm, pos_enc.pe,
#       transformer.N.{attn,norm1,norm2,ffn.*},
#       actor_head.{0,1,3}, critic_head.{0,1,3}
# ======================================================================
class _TransformerBlock(nn.Module):
    def __init__(self, d_model=128, nhead=4, dim_ff=512, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, dim_ff),   # ffn.0
            nn.GELU(),                    # ffn.1
            nn.Dropout(dropout),          # ffn.2
            nn.Linear(dim_ff, d_model),   # ffn.3
        )

    def forward(self, x):
        h, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + h
        x = x + self.ffn(self.norm2(x))
        return x


class _PatchEmbed(nn.Module):
    def __init__(self, in_ch=3, d_model=128):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return self.norm(x)


class KaroTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4, dim_ff=512, board_size=7):
        super().__init__()
        n = board_size * board_size

        self.patch_embed = _PatchEmbed(3, d_model)

        class _PE(nn.Module):
            def __init__(self):
                super().__init__()
                self.pe = nn.Parameter(torch.zeros(1, n, d_model))
            def forward(self, x): return x + self.pe
        self.pos_enc = _PE()

        self.transformer = nn.ModuleList([
            _TransformerBlock(d_model, nhead, dim_ff) for _ in range(num_layers)
        ])
        self.actor_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1),
        )
        self.critic_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1),
        )

    def forward(self, obs):
        x = self.patch_embed(obs)
        x = self.pos_enc(x)
        for blk in self.transformer:
            x = blk(x)
        policy = self.actor_head(x).squeeze(-1)
        value  = self.critic_head(x.mean(dim=1))
        return policy, value


# ======================================================================
# KIEN TRUC 3: Hybrid CNN-Attention  (4rule3sup...)
# Keys: stem.*, body.N.{qkv, proj, norm1, norm2, mlp.*}, a_head.*, c_head.*
# ======================================================================
class _ConvAttnBlock(nn.Module):
    """
    Convolutional Attention Block (post-norm).
      qkv  : Conv2d(ch, ch*3, 1)        -- [384, 128, 1, 1]
      proj : Conv2d(ch, ch, 1)           -- [128, 128, 1, 1]
      norm1: BatchNorm2d(ch)
      norm2: BatchNorm2d(ch)
      mlp  : Sequential( Conv2d(ch, ch*4, 1), GELU, Conv2d(ch*4, ch, 1) )
               mlp.0 = [512,128,1,1], mlp.2 = [128,512,1,1]
    """
    def __init__(self, ch=128, num_heads=4, mlp_ratio=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale     = (ch // num_heads) ** -0.5
        self.qkv  = nn.Conv2d(ch, ch * 3, 1, bias=False)
        self.proj = nn.Conv2d(ch, ch, 1, bias=False)
        self.norm1 = nn.BatchNorm2d(ch)
        self.norm2 = nn.BatchNorm2d(ch)
        self.mlp = nn.Sequential(
            nn.Conv2d(ch, ch * mlp_ratio, 1),   # mlp.0
            nn.GELU(),                           # mlp.1 (no params)
            nn.Conv2d(ch * mlp_ratio, ch, 1),   # mlp.2
        )

    def forward(self, x):
        B, C, H, W = x.shape
        N = H * W
        heads     = self.num_heads
        head_dim  = C // heads

        qkv = self.qkv(x).reshape(B, 3, heads, head_dim, N)
        q = qkv[:, 0].permute(0, 1, 3, 2)   # (B, heads, N, head_dim)
        k = qkv[:, 1].permute(0, 1, 3, 2)
        v = qkv[:, 2].permute(0, 1, 3, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(-1)
        out  = (attn @ v).permute(0, 1, 3, 2).reshape(B, C, H, W)
        out  = self.proj(out)

        x = self.norm1(x + out)
        x = self.norm2(x + self.mlp(x))
        return x


class HybridCNNAttn(nn.Module):
    def __init__(self, in_ch=3, hidden=128, n_blocks=4, board_size=7):
        super().__init__()
        n = board_size * board_size
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
        )
        self.body = nn.ModuleList([_ConvAttnBlock(hidden) for _ in range(n_blocks)])
        self.a_head = nn.Sequential(
            nn.Conv2d(hidden, 32, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * n, n),
        )
        self.c_head = nn.Sequential(
            nn.Conv2d(hidden, 16, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.Flatten(),
            nn.Linear(16 * n, 256), nn.ReLU(), nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.stem(x)
        for blk in self.body:
            x = blk(x)
        return self.a_head(x), self.c_head(x)


# ======================================================================
# AUTO-DETECT & LOAD BAT KY MODEL NAO
# ======================================================================
def _detect(sd):
    """Phan biet kien truc tu cac key trong state_dict."""
    first = next(iter(sd.keys()))
    if first.startswith('patch_embed.'):
        return 'transformer_v2'
    if first.startswith('stem.'):
        # Phan biet CNN-ResBlock vs CNN-Attention
        if any(k.startswith('body.0.net.') for k in sd):
            return 'cnn'
        if any(k.startswith('body.0.qkv.') for k in sd):
            return 'hybrid'
    raise ValueError(f"Khong nhan ra kien truc. First key: '{first}'")


def load_model(path):
    """Returns (net, in_ch, type_str)."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['net'] if isinstance(ck, dict) and 'net' in ck else ck

    arch = _detect(sd)

    if arch == 'cnn':
        in_ch = sd['stem.0.weight'].size(1)
        net = ActorCriticNet(in_ch=in_ch).to(device)
        net.load_state_dict(sd)
        return net, in_ch, 'CNN'

    elif arch == 'hybrid':
        in_ch = sd['stem.0.weight'].size(1)
        n_blocks = sum(1 for k in sd if k.startswith('body.') and k.endswith('.qkv.weight'))
        net = HybridCNNAttn(in_ch=in_ch, n_blocks=n_blocks).to(device)
        net.load_state_dict(sd)
        return net, in_ch, 'Hybrid-CNN-Attn'

    elif arch == 'transformer_v2':
        net = KaroTransformerV2().to(device)
        net.load_state_dict(sd)
        return net, 3, 'Transformer-V2'

    else:
        raise ValueError(f"Kien truc chua duoc ho tro: {arch}")


# ======================================================================
# UNIVERSAL AGENT
# ======================================================================
class UniversalAgent:
    def __init__(self, model_path, ai_player):
        self.ai_player = ai_player
        self.net, self.in_ch, mtype = load_model(model_path)
        self.model_type = mtype
        self.net.eval()
        name = model_path.replace('\\', '/').split('/')[-1]
        sym  = 'X(truoc)' if ai_player == 1 else 'O(sau)'
        print(f"  OK [{mtype}] {name} | player={sym}")

    def _heuristic_bonus(self, env, legal):
        opp   = -self.ai_player
        bonus = torch.zeros(BOARD_SIZE * BOARD_SIZE)
        for r, c in legal:
            idx = r * BOARD_SIZE + c
            env.board[r, c] = self.ai_player
            own3 = env.threat_score_at(r, c, self.ai_player, WIN_LENGTH)
            own2 = env.threat_score_at(r, c, self.ai_player, 2)
            env.board[r, c] = opp
            opp3 = env.threat_score_at(r, c, opp, WIN_LENGTH - 1)
            opp2 = env.threat_score_at(r, c, opp, 2)
            env.board[r, c] = 0
            if own3 > 0: bonus[idx] += 20.0
            if opp3 > 0: bonus[idx] += 15.0
            bonus[idx] += 2.0 * own2
            bonus[idx] += 1.0 * opp2
        return bonus

    @torch.no_grad()
    def select_action(self, env):
        legal     = env.legal_moves()
        legal_idx = [r * BOARD_SIZE + c for r, c in legal]
        state_arr = env._state_as(self.ai_player, channels=self.in_ch)
        st        = torch.FloatTensor(state_arr).unsqueeze(0).to(device)

        out    = self.net(st)
        logits = out[0]               # always policy logits

        mask   = torch.full((BOARD_SIZE * BOARD_SIZE,), float('-inf'))
        mask[legal_idx] = 0.0
        masked = logits.squeeze(0) + mask.to(device)
        bonus  = self._heuristic_bonus(env, legal)
        masked = masked + bonus.to(device)
        probs  = F.softmax(masked, dim=-1)
        action = probs.argmax().item()
        return divmod(action, BOARD_SIZE)


# ======================================================================
# VONG DAU
# ======================================================================
def play_match(agent1, agent2):
    env = CaroEnv()
    while not env.done:
        if env.current == 1:
            move = agent1.select_action(env)
        else:
            move = agent2.select_action(env)
        env.step(move)
    return env.winner


def run_tournament(path1, path2, num_games=10):
    n1 = path1.replace('\\', '/').split('/')[-1]
    n2 = path2.replace('\\', '/').split('/')[-1]

    print(f"\n[+] Loading Model 1: {n1}")
    m1_p1 = UniversalAgent(path1, ai_player=1)
    m1_p2 = UniversalAgent(path1, ai_player=-1)

    print(f"\n[+] Loading Model 2: {n2}")
    m2_p1 = UniversalAgent(path2, ai_player=1)
    m2_p2 = UniversalAgent(path2, ai_player=-1)

    m1_wins, m2_wins, draws = 0, 0, 0
    half = max(1, num_games // 2)

    print(f"\n--- LUOT 1: {n1} (X) vs {n2} (O) [{half} van] ---")
    for i in range(half):
        w = play_match(m1_p1, m2_p2)
        if w == 1:   m1_wins += 1
        elif w == -1: m2_wins += 1
        else:         draws   += 1
        r = 'Hoa' if w == 0 else (f'{n1} Thang' if w == 1 else f'{n2} Thang')
        print(f"  Van {i+1:2d}: {r}")

    print(f"\n--- LUOT 2: {n2} (X) vs {n1} (O) [{half} van] ---")
    for i in range(half):
        w = play_match(m2_p1, m1_p2)
        if w == 1:   m2_wins += 1
        elif w == -1: m1_wins += 1
        else:         draws   += 1
        r = 'Hoa' if w == 0 else (f'{n2} Thang' if w == 1 else f'{n1} Thang')
        print(f"  Van {i+1:2d}: {r}")

    total = m1_wins + m2_wins + draws
    print(f"\n{'='*55}")
    print(f"  KET QUA TONG HOP ({total} van)")
    print(f"{'='*55}")
    print(f"  {n1:30s}: {m1_wins:3d} ({m1_wins/total*100:.1f}%)")
    print(f"  {n2:30s}: {m2_wins:3d} ({m2_wins/total*100:.1f}%)")
    print(f"  {'Hoa':30s}: {draws:3d} ({draws/total*100:.1f}%)")
    print(f"{'='*55}\n")


# ======================================================================
# ENTRY POINT  <-- chinh duong dan 2 model o day
# ======================================================================
if __name__ == "__main__":
    p1 = '5heu_v4.pth'
    p2 = '4rule3sup.pth'
    run_tournament(p1, p2, num_games=10)
