"""
BPE (Byte Pair Encoding) トークナイザーの実装

BPEの基本的な考え方：
  1. テキストをUTF-8バイト列に変換し、各バイトを1トークンとして扱う
  2. 隣り合うトークンのペアで最も出現頻度が高いものを新しいトークンにまとめる
  3. これをN回繰り返すことで、頻出パターンが1トークンに圧縮される

このアルゴリズムにより、単語・文字・サブワードの境界を
コーパスから自動的に学習できる（GPT系モデルが使うBPEの原型）。
"""


class BPETokenizer:
    def __init__(self):
        # マージルール: (id_a, id_b) -> new_id
        # 学習順序を保持するために dict を使う（Python 3.7+ では挿入順が保証される）
        self.merges: dict[tuple[int, int], int] = {}

        # 語彙テーブル: id -> bytes
        # 初期語彙は 0〜255 の単一バイト（UTF-8の全バイト値を網羅）
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    # ------------------------------------------------------------------ #
    #  内部ユーティリティ                                                   #
    # ------------------------------------------------------------------ #

    def _get_pairs_count(self, ids: list[int]) -> dict[tuple[int, int], int]:
        """トークン列 ids 中の全隣接ペアの出現回数を数える。"""
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):          # (ids[0],ids[1]), (ids[1],ids[2]), ...
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _get_pairs_count_copy(self, ids: list[int]) -> dict[tuple[int, int], int]:
        counts: dict[tuple[int, int], int] = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        """
        ids の中で pair が連続して現れる箇所をすべて new_id に置換して返す。

        例: ids=[1,2,3,2,3], pair=(2,3), new_id=99 → [1,99,99]
        """
        result: list[int] = []
        i = 0
        while i < len(ids):
            # 現在位置が pair の先頭に一致し、かつ次の要素も存在する場合にマージ
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                result.append(new_id)
                i += 2          # ペアの2要素を消費したので2進める
            else:
                result.append(ids[i])
                i += 1
        return result

    # ------------------------------------------------------------------ #
    #  学習                                                                #
    # ------------------------------------------------------------------ #

    def train(self, text: str, num_merges: int) -> None:
        """
        テキストから BPE マージルールを学習する。

        Parameters
        ----------
        text       : 学習テキスト（任意の Unicode 文字列）
        num_merges : マージを行う回数 = 追加する語彙数
        """
        # ステップ1: テキストを UTF-8 バイト列に変換し、int のリストとして扱う
        ids: list[int] = list(text.encode("utf-8"))
        initial_len = len(ids)

        print(f"=== BPE 学習開始 ===")
        print(f"入力テキスト長        : {len(text)} 文字")
        print(f"初期トークン数 (バイト): {initial_len}")
        print(f"マージ回数            : {num_merges}")
        print()

        for step in range(num_merges):
            # ステップ2: 現在のトークン列で全ペアの出現頻度を集計
            counts = self._get_pairs_count(ids)
            if not counts:
                print(f"  [ステップ {step + 1}] ペアが存在しないため学習終了。")
                break

            # ステップ3: 最頻出ペアを選択
            best_pair = max(counts, key=lambda p: counts[p])
            best_freq = counts[best_pair]

            # ステップ4: 新しいトークン ID を割り当てる（256 から順番に）
            new_id = 256 + step

            # ステップ5: マージルールと語彙テーブルを更新
            self.merges[best_pair] = new_id
            self.vocab[new_id] = self.vocab[best_pair[0]] + self.vocab[best_pair[1]]

            # ステップ6: トークン列にマージを適用
            ids_before = len(ids)
            ids = self._merge(ids, best_pair, new_id)
            ids_after = len(ids)

            # 学習ログを出力（バイト値は可読形式でも表示）
            a_repr = self.vocab[best_pair[0]]
            b_repr = self.vocab[best_pair[1]]
            new_repr = self.vocab[new_id]
            print(
                f"  ステップ {step + 1:3d}: "
                f"{a_repr} + {b_repr} → {new_repr}  "
                f"(new_id={new_id}, 頻度={best_freq}, "
                f"トークン数: {ids_before} → {ids_after}, "
                f"削減={ids_before - ids_after})"
            )

        final_len = len(ids)
        compression = final_len / initial_len * 100
        print()
        print(f"=== 学習完了 ===")
        print(f"語彙サイズ    : {len(self.vocab)} トークン（初期256 + {len(self.merges)} マージ）")
        print(f"最終トークン数: {final_len}  （初期 {initial_len} → 圧縮率 {compression:.1f}%）")
        print()

    # ------------------------------------------------------------------ #
    #  エンコード                                                          #
    # ------------------------------------------------------------------ #

    def encode(self, text: str) -> list[int]:
        """
        テキストをトークン ID 列に変換する。

        学習済みのマージルールを **学習順に** 適用していくことで、
        BPE の貪欲マッチを再現する。
        """
        # まず UTF-8 バイト列に変換（各バイトが初期トークン ID と一致）
        ids: list[int] = list(text.encode("utf-8"))

        # マージルールを学習順に適用（辞書の挿入順を利用）
        for pair, new_id in self.merges.items():
            ids = self._merge(ids, pair, new_id)

        return ids

    # ------------------------------------------------------------------ #
    #  デコード                                                            #
    # ------------------------------------------------------------------ #

    def decode(self, ids: list[int]) -> str:
        """
        トークン ID 列をテキストに復元する。

        各 ID を語彙テーブルで bytes に変換して結合し、UTF-8 でデコードする。
        """
        # 各トークン ID を bytes に変換してから結合
        token_bytes: bytes = b"".join(self.vocab[i] for i in ids)

        # UTF-8 として文字列に復元
        # errors="replace" にすることで、不完全なバイト列も安全に処理できる
        return token_bytes.decode("utf-8", errors="replace")
