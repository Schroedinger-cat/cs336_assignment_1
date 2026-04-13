import regex as re

from collections.abc import Iterable

class BPETokenizer:

    def __init__(self,vocab,merges,special_tokens):
        self.vocab = vocab
        self.id_to_byte = vocab
        self.byte_to_id = {v:b for b,v in vocab.items()}
        self.merges = {pair:i for i,pair in enumerate(merges)}

        self.specail_tokens = special_tokens or []

        if special_tokens:
            sort_special = sorted(self.specail_tokens ,key=len,reverse=True)
            special_pattern = "|".join(re.escape(t) for t in sort_special)
            self.special_regex = re.compile(special_pattern)
        else:
            self.special_regex = None

        self.gpt2_pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def encode(self,text):
        if not text:
            return []
        if not self.special_regex:
            return self._encode_text_segment(text)

        token = []

        last_pos = 0

        for match in self.special_regex.finditer(text):
            pre_text = text[last_pos:match.start()]
            if pre_text:
                token.extend(self._encode_text_segment(pre_text))
                special_tok = match.group()
                token.append(self.bytes_to_id(special_tok.encode("utf-8")))
                last_pos = match.end()

            remain_text = text[last_pos:]
            if remain_text:
                token.extend(self._encode_text_segment(remain_text))

        return token


    def _encode_text_segment(self,text):
        ids = []

        pre_tokens = self.gpt2_pat.findall(text)

        for p_token in pre_tokens:
            bytes_parts = [bytes([i]) for i in p_token.encode("utf-8")]
            while len(bytes_parts)>=2:
                best_pair = None
                min_rank = float("inf")
                for i in len(bytes_parts) - 1:
                    pair = (bytes_parts[i] + bytes_parts[i+1])
                    if pair in merges:
                        rank = merges[pair]
                        if rank < min_rank:
                            min_rank = rank
                            best_pair = pair
                if best_pair:
                    break

                new_token = []
                i = 0
                while i < len(bytes_parts):
                    if i <= len(bytes_parts) - 1 and (bytes_parts[i],bytes_parts[i+1]) == best_pair:
                        new_token.append(best_pair[0]+best_pair[1])
                        i+=2
                    else:
                        new_token.append(bytes_parts[i])
                        i+=1
                    bytes_parts = new_token

            for part in bytes_parts:
                ids.append(self.byte_to_id(part))

        return ids

    def decode(self,ids):
        bytes_segments = [self.id_to_byte[i] for i in ids]
        full_bytes = b"".join(bytes_segments)
        return full_bytes.decode("utf-8",errors="replace")

    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        """
        内存高效的迭代编码器。
        参数:
            iterable: 一个可迭代的字符串对象（例如文件句柄）。
        返回:
            一个生成器，逐个产出编码后的 ID。用于处理无法一次性读入内存的大文件。
        """
        for chunk in iterable:
            # 对每一块文本进行编码，并通过 yield 吐出结果
            yield from self.encode(chunk)
