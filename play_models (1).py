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
class _TransformerBlock(nn.Module):
    """
    Pre-norm transformer block.
    FFN: Sequential( Linear(d->ff), GELU, Dropout, Linear(ff->d) )
         indices:        0               1      2          3
    """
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
    """patch_embed.proj (Conv2d 1x1) + patch_embed.norm (LayerNorm)"""
    def __init__(self, in_ch=3, d_model=128):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, d_model, kernel_size=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.proj(x)                   # (B,128,7,7)
        x = x.flatten(2).transpose(1, 2)   # (B,49,128)
        return self.norm(x)


class _PosEnc(nn.Module):
    """pos_enc.pe"""
    def __init__(self, n_tokens, d_model):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, n_tokens, d_model))

    def forward(self, x):
        return x + self.pe


class KaroTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=4, dim_ff=512, board_size=7):
        super().__init__()
        n = board_size * board_size   # 49

        self.patch_embed = _PatchEmbed(3, d_model)
        self.pos_enc     = _PosEnc(n, d_model)
        self.transformer = nn.ModuleList([
            _TransformerBlock(d_model, nhead, dim_ff) for _ in range(num_layers)
        ])
        # actor_head: LN -> Linear(128->64) -> GELU -> Linear(64->1) per token
        self.actor_head = nn.Sequential(
            nn.LayerNorm(d_model),    # [0]
            nn.Linear(d_model, 64),   # [1]
            nn.GELU(),                # [2]
            nn.Linear(64, 1),         # [3]
        )
        # critic_head: LN -> Linear(128->128) -> GELU -> Linear(128->1) global
        self.critic_head = nn.Sequential(
            nn.LayerNorm(d_model),         # [0]
            nn.Linear(d_model, d_model),   # [1]
            nn.GELU(),                     # [2]
            nn.Linear(d_model, 1),         # [3]
        )

    def forward(self, obs):
        x = self.patch_embed(obs)   # (B,49,128)
        x = self.pos_enc(x)
        for blk in self.transformer:
            x = blk(x)
        policy = self.actor_head(x).squeeze(-1)   # (B,49)
        value  = self.critic_head(x.mean(dim=1))  # (B,1)
        return policy, value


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

    if first_key.startswith('stem.'):
        in_ch = sd['stem.0.weight'].size(1)
        net = ActorCriticNet(in_ch=in_ch).to(device)
        net.load_state_dict(sd)
        return net, in_ch, 'CNN'

    elif first_key.startswith('patch_embed.'):
        net = KaroTransformerV2().to(device)
        net.load_state_dict(sd)
        return net, 3, 'Transformer-V2'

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
