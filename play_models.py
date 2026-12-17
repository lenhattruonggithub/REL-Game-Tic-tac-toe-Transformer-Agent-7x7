import sys, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from play_caro import CaroEnv, ActorCriticNet, BOARD_SIZE, WIN_LENGTH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ======================================================================
# KIEN TRUC 2: Transformer V2 (transformer.pth)
# Keys: patch_embed.proj.*, patch_embed.norm.*, pos_enc.pe,
#       transformer.N.attn.*, transformer.N.norm1/2.*,
#       transformer.N.ffn.0(Linear128->512), ffn.3(Linear512->128)
#       actor_head.0(LN) .1(Lin128->64) .3(Lin64->1)
#       critic_head.0(LN) .1(Lin128->128) .3(Lin128->1)
# ======================================================================

class SelfAttentionBlock(nn.Module):
    """Self-Attention + MLP block (giống Transformer encoder block trên feature map 2D)"""
    def __init__(self, channels, num_heads=4):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        # QKV projection
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1, bias=False)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)

        # LayerNorm thay bằng BatchNorm2d (phù hợp với CNN nhỏ)
        self.norm1 = nn.BatchNorm2d(channels)
        self.norm2 = nn.BatchNorm2d(channels)

        # Feed-forward (MLP)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 4, channels, kernel_size=1)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        residual = x

        # ------------------ Multi-Head Self-Attention ------------------
        qkv = self.qkv(x)                                      # (B, 3C, H, W)
        qkv = qkv.reshape(B, 3, self.num_heads, self.head_dim, H*W)
        qkv = qkv.permute(1, 0, 2, 4, 3)                       # (3, B, heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)   # scaled dot-product
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).transpose(-2, -1).reshape(B, C, H, W)     # trở lại không gian 2D
        out = self.proj(out)

        x = residual + F.relu(self.norm1(out))                     # residual + norm

        # ------------------ MLP ------------------
        residual = x
        x = self.mlp(x)
        x = residual + F.relu(self.norm2(x))

        return x


class ActorCriticNet2(nn.Module):
    def __init__(self, in_ch=3, n_act=BOARD_SIZE*BOARD_SIZE, hidden=128, n_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True)
        )

        # Thay vì ResBlock → dùng SelfAttentionBlock
        self.body = nn.Sequential(*[SelfAttentionBlock(hidden, num_heads=4)
                                    for _ in range(n_blocks)])

        # Actor head
        self.a_head = nn.Sequential(
            nn.Conv2d(hidden, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, n_act)
        )

        # Critic head
        self.c_head = nn.Sequential(
            nn.Conv2d(hidden, 16, kernel_size=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(16 * BOARD_SIZE * BOARD_SIZE, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.body(x)
        return self.a_head(x), self.c_head(x)



# ======================================================================
# AUTO-DETECT & LOAD BAT KY MODEL NAO
# ======================================================================
def load_model(path):
    """
    Returns (net, in_ch, type_str).
    Detection based on first key of state_dict.
    """
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['net'] if isinstance(ck, dict) and 'net' in ck else ck
    first_key = next(iter(sd.keys()))
    if first_key.startswith('patch_embed.'):
            net = ActorCriticNet2().to(device)
            net.load_state_dict(sd)
            return net, 3, 'Transformer-V2'
    elif first_key.startswith('stem.'):
        in_ch = sd['stem.0.weight'].size(1)
        net = ActorCriticNet(in_ch=in_ch).to(device)
        net.load_state_dict(sd)
        return net, in_ch, 'CNN'



    else:
        raise ValueError(
            f"Khong nhan ra kien truc cua '{path}'.\n"
            f"  First key: '{first_key}'\n"
            f"  Tat ca keys: {list(sd.keys())[:10]}"
        )


# ======================================================================
# UNIVERSAL AGENT
# ======================================================================
class UniversalAgent:
    def __init__(self, model_path, ai_player):
        self.ai_player = ai_player
        self.net, self.in_ch, mtype = load_model(model_path)
        self.model_type = mtype
        self.net.eval()
        name = model_path.split('/')[-1]
        player_str = 'X(di truoc)' if ai_player == 1 else 'O(di sau)'
        print(f"  OK [{mtype}] {name} | in_ch={self.in_ch} | player={player_str}")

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
        logits = out[0]   # first return value is always policy logits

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
    name1 = path1.split('/')[-1]
    name2 = path2.split('/')[-1]

    print(f"\n[+] Loading Model 1: {name1}")
    m1_p1 = UniversalAgent(path1, ai_player=1)
    m1_p2 = UniversalAgent(path1, ai_player=-1)

    print(f"\n[+] Loading Model 2: {name2}")
    m2_p1 = UniversalAgent(path2, ai_player=1)
    m2_p2 = UniversalAgent(path2, ai_player=-1)

    m1_wins, m2_wins, draws = 0, 0, 0
    half = max(1, num_games // 2)

    print(f"\n--- LUOT 1: {name1} (X) vs {name2} (O)  [{half} van] ---")
    for i in range(half):
        winner = play_match(m1_p1, m2_p2)
        if   winner ==  1: m1_wins += 1
        elif winner == -1: m2_wins += 1
        else:              draws   += 1
        r = 'Hoa' if winner == 0 else (f'{name1} Thang' if winner == 1 else f'{name2} Thang')
        print(f"  Van {i+1:2d}: {r}")

    print(f"\n--- LUOT 2: {name2} (X) vs {name1} (O)  [{half} van] ---")
    for i in range(half):
        winner = play_match(m2_p1, m1_p2)
        if   winner ==  1: m2_wins += 1
        elif winner == -1: m1_wins += 1
        else:              draws   += 1
        r = 'Hoa' if winner == 0 else (f'{name2} Thang' if winner == 1 else f'{name1} Thang')
        print(f"  Van {i+1:2d}: {r}")

    total = m1_wins + m2_wins + draws
    print(f"\n{'='*55}")
    print(f"  KET QUA TONG HOP  ({total} van)")
    print(f"{'='*55}")
    print(f"  {name1:30s}: {m1_wins:3d} thang  ({m1_wins/total*100:.1f}%)")
    print(f"  {name2:30s}: {m2_wins:3d} thang  ({m2_wins/total*100:.1f}%)")
    print(f"  {'Hoa':30s}: {draws:3d}         ({draws/total*100:.1f}%)")
    print(f"{'='*55}\n")


# ======================================================================
# ENTRY POINT  <-- chinh duong dan model o day
# ======================================================================
if __name__ == "__main__":
    p1 = '5heu_v4.pth'
    p2 = '4rule3sup.pth'
    run_tournament(p1, p2, num_games=10)
