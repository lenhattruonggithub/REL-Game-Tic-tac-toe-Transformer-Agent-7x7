"""
play_caro.py  –  Chơi Caro 7x7 với AI agent đã được train sẵn.

Chạy:
    python play_caro.py                        # dùng model mặc định (caro_ac_v2.pth)
    python play_caro.py --model my_model.pth   # chỉ định file model khác

Model caro_ac_v2.pth được train với agent_player=1 (X, đi trước).
Khi bạn chọn đi trước → bạn là X, AI là O  (AI sẽ flip board để suy nghĩ đúng vai).
Khi bạn chọn đi sau  → bạn là O, AI là X  (AI dùng trực tiếp model).
"""

import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────
# Constants (phải khớp với lúc train)
# ─────────────────────────────────────────────────────────────
BOARD_SIZE = 7
WIN_LENGTH = 4
CENTER     = (3, 3)

# ─────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────────────────────
# Môi trường
# ─────────────────────────────────────────────────────────────
class CaroEnv:
    """7×7 Caro. player 1=X (first), -1=O (second)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.board      = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
        self.current    = 1
        self.done       = False
        self.winner     = 0
        self.move_count = 0
        return self._state()

    def _state(self):
        ch1 = (self.board ==  1).astype(np.float32)
        ch2 = (self.board == -1).astype(np.float32)
        ch3 = np.full(
            (BOARD_SIZE, BOARD_SIZE),
            1.0 if self.current == 1 else 0.0,
            dtype=np.float32,
        )
        return np.stack([ch1, ch2, ch3])   # (3,7,7)

    def _state_as(self, p, channels=3):
        if p == 1 and channels == 3:
            return self._state()
        # flip: quân của p thành ch1, quân đối thủ thành ch2
        ch1 = (self.board == p).astype(np.float32)
        ch2 = (self.board == -p).astype(np.float32)
        if channels == 2:
            return np.stack([ch1, ch2])
        ch3 = np.full((BOARD_SIZE, BOARD_SIZE), 1.0, dtype=np.float32)  # luôn "đang đi"
        return np.stack([ch1, ch2, ch3])

    def legal_moves(self):
        moves = []
        for r in range(BOARD_SIZE):
            for c in range(BOARD_SIZE):
                if self.board[r, c] == 0:
                    if self.move_count == 0 and (r, c) == CENTER:
                        continue
                    moves.append((r, c))
        return moves

    def step(self, action):
        if isinstance(action, (int, np.integer)):
            r, c = divmod(int(action), BOARD_SIZE)
        else:
            r, c = int(action[0]), int(action[1])
        assert self.board[r, c] == 0, f"Illegal move ({r},{c})"
        if self.move_count == 0 and (r, c) == CENTER:
            raise ValueError("First mover cannot play center!")
        self.board[r, c] = self.current
        self.move_count += 1
        reward = 0.0
        if self._check_win(r, c, self.current):
            reward = 1.0
            self.done = True
            self.winner = self.current
        elif not self.legal_moves():
            self.done = True
        self.current *= -1
        return self._state(), reward, self.done, {}

    def _check_win(self, r, c, p):
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            cnt = 1
            for s in (1, -1):
                nr, nc = r + s*dr, c + s*dc
                while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and self.board[nr, nc] == p:
                    cnt += 1; nr += s*dr; nc += s*dc
            if cnt >= WIN_LENGTH:
                return True
        return False

    def consecutive(self, r, c, p, length):
        best = 0
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            cnt = 1
            for s in (1, -1):
                nr, nc = r + s*dr, c + s*dc
                while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and self.board[nr, nc] == p:
                    cnt += 1; nr += s*dr; nc += s*dc
            best = max(best, cnt)
        return best

    def threat_score_at(self, r, c, p, length=2):
        score = 0
        for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
            cnt = 1
            for s in (1, -1):
                nr, nc = r + s*dr, c + s*dc
                while 0 <= nr < BOARD_SIZE and 0 <= nc < BOARD_SIZE and self.board[nr, nc] == p:
                    cnt += 1; nr += s*dr; nc += s*dc
            if cnt >= length:
                score += cnt
        return score

    def render(self):
        sym = {0: ".", 1: "X", -1: "O"}
        print("    " + "   ".join(str(i) for i in range(BOARD_SIZE)))
        print("  +" + "---" * BOARD_SIZE + "-+")
        for r in range(BOARD_SIZE):
            row = " | ".join(sym[int(self.board[r, c])] for c in range(BOARD_SIZE))
            print(f"{r} | {row} |")
        print("  +" + "---" * BOARD_SIZE + "-+")
        print()


# ─────────────────────────────────────────────────────────────
# Neural Network (giống hệt khi train)
# ─────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        return F.relu(self.net(x) + x)


class ActorCriticNet(nn.Module):
    def __init__(self, in_ch=3, n_act=BOARD_SIZE * BOARD_SIZE, hidden=128, n_res=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, hidden, 3, padding=1), nn.BatchNorm2d(hidden), nn.ReLU()
        )
        self.body = nn.Sequential(*[ResBlock(hidden) for _ in range(n_res)])
        self.a_head = nn.Sequential(
            nn.Conv2d(hidden, 32, 1), nn.BatchNorm2d(32), nn.ReLU(), nn.Flatten(),
            nn.Linear(32 * BOARD_SIZE * BOARD_SIZE, n_act),
        )
        self.c_head = nn.Sequential(
            nn.Conv2d(hidden, 16, 1), nn.BatchNorm2d(16), nn.ReLU(), nn.Flatten(),
            nn.Linear(16 * BOARD_SIZE * BOARD_SIZE, 256), nn.ReLU(), nn.Linear(256, 1),
        )

    def forward(self, x):
        x = self.body(self.stem(x))
        return self.a_head(x), self.c_head(x)


# ─────────────────────────────────────────────────────────────
# AI Agent  (chỉ inference, không train)
# ─────────────────────────────────────────────────────────────
class AIAgent:
    """
    ai_player: player ID thực sự của AI trên board (+1 hoặc -1).
    Model luôn được train theo góc nhìn của player +1,
    nên ta flip state khi AI đóng vai -1.
    """

    def __init__(self, model_path: str, ai_player: int):
        self.ai_player = ai_player
        
        # Load weights first to check input channels
        ck = torch.load(model_path, map_location=device,
                        weights_only=False)          # đọc toàn bộ checkpoint
        
        # Auto-detect channels (hỗ trợ cả model v2 cũ và model v3 mới)
        self.in_ch = ck["net"]["stem.0.weight"].size(1)
        
        self.net = ActorCriticNet(in_ch=self.in_ch).to(device)
        self.net.load_state_dict(ck["net"])
        self.net.eval()
        
        role = "X (đi trước)" if ai_player == 1 else "O (đi sau)"
        print(f"✅  Model loaded ({self.in_ch} channels) |  AI đóng vai: {role}")

    def _heuristic_bonus(self, env, legal):
        """Logit bonus chiến thuật (giống lúc train)."""
        opp   = -self.ai_player
        bonus = torch.zeros(BOARD_SIZE * BOARD_SIZE)
        for r, c in legal:
            idx = r * BOARD_SIZE + c
            # thử đặt quân
            env.board[r, c] = self.ai_player
            own3 = env.threat_score_at(r, c, self.ai_player, WIN_LENGTH)
            own2 = env.threat_score_at(r, c, self.ai_player, 2)
            env.board[r, c] = opp
            opp3 = env.threat_score_at(r, c, opp, WIN_LENGTH - 1)
            opp2 = env.threat_score_at(r, c, opp, 2)
            env.board[r, c] = 0   # restore

            if own3 > 0: bonus[idx] += 20.0
            if opp3 > 0: bonus[idx] += 15.0
            bonus[idx] += 2.0 * own2
            bonus[idx] += 1.0 * opp2
        return bonus

    @torch.no_grad()
    def select_action(self, env):
        legal     = env.legal_moves()
        legal_idx = [r * BOARD_SIZE + c for r, c in legal]

        # Feed state từ góc nhìn AI (luôn thấy mình là +1)
        state_arr = env._state_as(self.ai_player, channels=self.in_ch)
        st        = torch.FloatTensor(state_arr).unsqueeze(0).to(device)
        logits, _ = self.net(st)

        mask   = torch.full((BOARD_SIZE * BOARD_SIZE,), float("-inf"))
        mask[legal_idx] = 0.0
        masked = logits.squeeze(0) + mask.to(device)

        bonus  = self._heuristic_bonus(env, legal)
        masked = masked + bonus.to(device)

        probs  = F.softmax(masked, dim=-1)
        action = probs.argmax().item()
        return divmod(action, BOARD_SIZE)   # (row, col)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────
def parse_human_move(text: str, env: CaroEnv):
    """Đọc input 'r c' hoặc 'r,c'. Trả về (r,c) hoặc None."""
    text  = text.strip().replace(",", " ")
    parts = text.split()
    if len(parts) != 2:
        print("  ⚠  Nhập dạng:  hàng  cột   (ví dụ:  3 2)")
        return None
    try:
        r, c = int(parts[0]), int(parts[1])
    except ValueError:
        print("  ⚠  Tọa độ phải là số nguyên.")
        return None
    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
        print(f"  ⚠  Tọa độ phải trong khoảng [0, {BOARD_SIZE-1}].")
        return None
    if env.board[r, c] != 0:
        print("  ⚠  Ô đó đã có quân. Hãy chọn ô khác.")
        return None
    if env.move_count == 0 and (r, c) == CENTER:
        print(f"  ⚠  Nước đầu không được đánh vào ô trung tâm {CENTER}.")
        return None
    return (r, c)


# ─────────────────────────────────────────────────────────────
# Vòng lặp chơi chính
# ─────────────────────────────────────────────────────────────
def play_game(ai: AIAgent):
    env          = CaroEnv()
    _            = env.reset()
    human_player = -ai.ai_player          # người chơi là đối thủ của AI
    human_sym    = "X" if human_player == 1 else "O"
    ai_sym       = "O" if human_player == 1 else "X"

    print("\n" + "=" * 52)
    print(f"  🎮  Caro 7×7  |  Bạn: {human_sym}  |  AI: {ai_sym}")
    print("  Thắng khi có 4 quân liên tiếp (ngang/dọc/chéo).")
    print(f"  Ô trung tâm {CENTER} bị cấm ở nước đi ĐẦU TIÊN.")
    print("  Nhập nước đi: hàng  cột  (vd:  3 2)")
    print("=" * 52 + "\n")
    env.render()

    while not env.done:
        if env.current == human_player:
            # ── Lượt người chơi ──
            move = None
            while move is None:
                raw  = input(f"  Lượt của bạn ({human_sym}) → hàng cột: ")
                move = parse_human_move(raw, env)
            env.step(move)
            print(f"\n  Bạn đặt {human_sym} tại ({move[0]}, {move[1]})\n")
        else:
            # ── Lượt AI ──
            print(f"  AI ({ai_sym}) đang suy nghĩ…")
            move = ai.select_action(env)
            env.step(move)
            print(f"  AI đặt {ai_sym} tại ({move[0]}, {move[1]})\n")

        env.render()

    # ── Kết quả ──
    if env.winner == human_player:
        print("🎉  Chúc mừng! Bạn đã thắng!")
    elif env.winner == -human_player:
        print("🤖  AI thắng! Hãy thử lại nhé.")
    else:
        print("🤝  Hòa!")


# ─────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Chơi Caro 7x7 với AI agent đã train sẵn."
    )
    parser.add_argument(
        "--model",
        default=r"E:\ForREL\final_project\caro_ac_v2.pth",
        help=r"Đường dẫn file model (.pth). Mặc định: E:\ForREL\final_project\caro_ac_v2.pth",
    )
    args = parser.parse_args()

    print(f"\n  Device: {device}")

    # ── Hỏi người dùng chọn vai ──
    while True:
        choice = input(
            "\n  Bạn muốn đi trước (X) hay đi sau (O)?\n"
            "  Nhập  1  để đi trước,  2  để đi sau: "
        ).strip()
        if choice == "1":
            ai_player = -1   # AI là O
            break
        elif choice == "2":
            ai_player = 1    # AI là X (đúng với cách train)
            break
        else:
            print("  ⚠  Nhập  1  hoặc  2.")

    ai = AIAgent(model_path=args.model, ai_player=ai_player)

    while True:
        play_game(ai)
        again = input("\n  Chơi lại? (y/n): ").strip().lower()
        if again not in ("y", "yes", "có", "co"):
            print("  Tạm biệt! 👋")
            break


if __name__ == "__main__":
    main()
