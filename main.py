"""
BPE トークナイザーの動作確認スクリプト

日本語と英語が混在するテキストを使って
  学習 → エンコード → デコード
の一連の流れを実行し、圧縮率や復元の正確さを確認する。
"""

from tokenizer import BPETokenizer


# ------------------------------------------------------------------ #
#  学習用テキスト
#  日本語（マルチバイト）と英語（1バイト）が混在するほど
#  BPE の効果が分かりやすくなる
# ------------------------------------------------------------------ #
TRAIN_TEXT = """
自然言語処理（NLP）は人工知能の重要な分野です。
BPE（Byte Pair Encoding）はサブワードトークナイゼーションの手法で、
GPT や BERT などの大規模言語モデルで広く使われています。
日本語のような文字種が多い言語では、バイト単位から始めることで
未知語の問題を回避できます。亘さん、亘さん。亘さん！
Natural Language Processing (NLP) is an important field of AI.
BPE is a subword tokenization method used in large language models
such as GPT and BERT. Starting from byte-level tokens helps handle
unknown words in languages with large character sets like Japanese.
自然言語処理自然言語処理自然言語処理
BPE BPE BPE tokenizer tokenizer tokenizer tokenizer
"""

# エンコード・デコードの動作確認に使うテキスト（学習データの一部）
TEST_TEXT = "自然言語処理（NLP）は人工知能の重要な分野です。BPE is great! tokenizer 亘"


def show_separator(title: str = "") -> None:
    line = "─" * 60
    if title:
        print(f"\n{line}")
        print(f"  {title}")
        print(f"{line}")
    else:
        print(line)


def main() -> None:
    # ------------------------------------------------------------------ #
    #  1. トークナイザーの初期化と学習
    # ------------------------------------------------------------------ #
    show_separator("1. BPE 学習フェーズ")

    tokenizer = BPETokenizer()
    NUM_MERGES = 80          # マージ回数 = 追加する語彙数
    tokenizer.train(TRAIN_TEXT, num_merges=NUM_MERGES)

    # ------------------------------------------------------------------ #
    #  2. エンコード
    # ------------------------------------------------------------------ #
    show_separator("2. エンコード")

    print(f"入力テキスト: {TEST_TEXT!r}")
    print()

    # 参考: UTF-8 バイト列（BPE 適用前の初期トークン列）
    raw_bytes = list(TEST_TEXT.encode("utf-8"))
    print(f"UTF-8 バイト列 ({len(raw_bytes)} トークン):")
    print(f"  {raw_bytes}")
    print()

    # BPE エンコード後のトークン ID 列
    encoded = tokenizer.encode(TEST_TEXT)
    print(f"BPE トークン ID 列 ({len(encoded)} トークン):")
    print(f"  {encoded}")
    print()

    # 各トークン ID がどの bytes / 文字列に対応するかを表示
    print("トークン ID → バイト列 の対応:")
    for token_id in encoded:
        token_bytes = tokenizer.vocab[token_id]
        # 表示用に UTF-8 デコードを試みる（失敗時は hex 表現）
        try:
            token_str = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            token_str = token_bytes.hex()
        print(f"  ID {token_id:5d} → {token_bytes!r:30s}  ({token_str!r})")

    # ------------------------------------------------------------------ #
    #  3. デコード（元テキストへの復元）
    # ------------------------------------------------------------------ #
    show_separator("3. デコード")

    decoded = tokenizer.decode(encoded)
    print(f"デコード結果: {decoded!r}")
    print()

    # 元のテキストと完全一致するか確認
    if decoded == TEST_TEXT:
        print("復元チェック: OK — 元のテキストと完全一致")
    else:
        print("復元チェック: NG — テキストが一致しません")
        print(f"  期待: {TEST_TEXT!r}")
        print(f"  実際: {decoded!r}")

    # ------------------------------------------------------------------ #
    #  4. 圧縮率の表示
    # ------------------------------------------------------------------ #
    show_separator("4. 圧縮率レポート")

    byte_count    = len(TEST_TEXT.encode("utf-8"))   # BPE 適用前（バイト数）
    token_count   = len(encoded)                      # BPE 適用後（トークン数）
    compression   = token_count / byte_count * 100

    print(f"テスト文字列         : {len(TEST_TEXT)} 文字")
    print(f"UTF-8 バイト数       : {byte_count} バイト  （≒ BPE 前のトークン数）")
    print(f"BPE トークン数       : {token_count}")
    print(f"圧縮率               : {compression:.1f}%  （{token_count}/{byte_count}）")
    print(f"削減トークン数       : {byte_count - token_count}  （{100 - compression:.1f}% 削減）")
    print()

    # 学習テキスト全体での圧縮率も表示
    show_separator("4b. 学習テキスト全体の圧縮率")
    train_bytes  = list(TRAIN_TEXT.encode("utf-8"))
    train_tokens = tokenizer.encode(TRAIN_TEXT)
    train_compression = len(train_tokens) / len(train_bytes) * 100

    print(f"学習テキスト文字数   : {len(TRAIN_TEXT)} 文字")
    print(f"UTF-8 バイト数       : {len(train_bytes)}")
    print(f"BPE トークン数       : {len(train_tokens)}")
    print(f"圧縮率               : {train_compression:.1f}%  （{100 - train_compression:.1f}% 削減）")

    # ------------------------------------------------------------------ #
    #  5. 語彙の確認（追加トークンのみ抜粋）
    # ------------------------------------------------------------------ #
    show_separator("5. 学習済みマージ語彙（上位20件）")

    print(f"{'ID':>6}  {'バイト列':35}  デコード例")
    print("─" * 65)
    for i, (token_id, token_bytes) in enumerate(
        list(tokenizer.vocab.items())[256:]  # ID 256 以降が学習で追加されたトークン
    ):
        if i >= 20:
            print(f"  ... （残り {len(tokenizer.vocab) - 256 - 20} トークン省略）")
            break
        try:
            decoded_token = token_bytes.decode("utf-8")
        except UnicodeDecodeError:
            decoded_token = f"<{token_bytes.hex()}>"
        print(f"  {token_id:5d}  {str(token_bytes):35s}  {decoded_token!r}")

    show_separator()
    print("完了")


if __name__ == "__main__":
    main()
