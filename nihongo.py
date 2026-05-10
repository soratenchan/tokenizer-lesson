text = "hello world"
bytes_list = list(text.encode("utf-8"))
print(bytes_list)
print(f"文字数: {len(text)}, バイト数: {len(bytes_list)}")