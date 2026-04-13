import os
from collections import defaultdict, Counter

import fontTools.t1Lib
import regex as re
import json

def train_bpe(input_path,vocab_size,special_words):
    vocab = {i:bytes([i]) for i in range(256)}

    num_merges = vocab_size - 256 - len(special_words)

    with open(input_path, "r", encoding="utf-8") as f:
        text = f.read()

    if special_words:
        special_regex = "|".join(re.escape(t) for t in special_words)
        parts = re.split(f"{special_regex}",text)
        train_segments = [p for p in parts if p is not special_words]
    else:
        train_segments = [text]

    gpt2_pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    raw_counts = Counter()
    for segment in train_segments:
        words = gpt2_pat.findall(segment)
        for word in words:
            raw_counts[tuple(bytes([b]) for b in word.encode("utf-8"))] += 1
    word_list = []
    count_list = []
    for word_tuple,freq in raw_counts.items():
        word_list.append(word_tuple)
        count_list.append(freq)
    stats = defaultdict(int)
    indices = defaultdict(set)
    for idx,word in enumerate(word_list):
        freq = count_list(idx)
        for i in range(len(word)-1) :
            pair = (word[i],word[i+1])
            stats[pair] += freq
            indices[pair] = idx

    merge = []
    for _ in range(num_merges):
        if not stats:
            break
        best_pair = max(stats.items,key = lambda x : (x[1],x[0]) )[0]
        if stats[pair] <= 0:
            break
        merge.append(best_pair)
        new_token = best_pair[0] + best_pair[1]
        relevant_indices = list(indices[best_pair])

        for idx in relevant_indices:
            word = word_list[idx]
            freq = count_list[idx]
            i = 0
            while i <= len(word)-1:
                if word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                    if i>0 :
                        prev_pair = (word[i-1],word[i])
                        stats[prev_pair] -= freq
                        if stats[prev_pair] == 0:
                            del stats[prev_pair]
                    if i<len(word)-2 :
                        next_pair = (word[i+1],word[i+2])
                        stats[next_pair] -= freq
                        if stats[next_pair] == 0:
                            del stats[next_pair]
                    word[i] = new_token
                    del word[i+1]
                    if i>0:
                        new_pair = (word[i-1],word[i])
                        stats[new_pair] += freq
                        indices[new_pair].add(idx)
                    if i<len(word)-1:
                        new_pair = (word[i],word[i+1])
                        stats[new_pair] += freq
                        indices[new_pair].add(idx)
                else :
                    i += 1

        if best_pair in stats : del stats[best_pair]
        if best_pair in indices : del indices[best_pair]

    for pair in merge:
        new_id = len(vocab)
        vocab[new_id] = pair[0] + pair[1]

    for s_tok in special_words:
        t_tok = s_tok.encode("utf-8")
        vocab[len(vocab)] = t_tok

    return vocab,merge

def bytes_to_unicode():
    """
    创建一个映射，将 0-255 字节映射为一组可见的 Unicode 字符。
    这是 GPT-2 源码中的标准做法。
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    cs = [chr(n) for n in cs]
    return dict(zip(bs, cs))


def save_tokenizer_files(vocab, merges, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # 初始化映射表
    byte_encoder = bytes_to_unicode()

    # 词表保存
    # 使用 byte_encoder 将 bytes 转换为可见字符串
    json_vocab = {
        k: "".join(byte_encoder[b] for b in v)
        for k, v in vocab.items()
    }
    with open(os.path.join(out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(json_vocab, f, indent=4)

    # 合并规则保存
    with open(os.path.join(out_dir, "merges.txt"), "w", encoding="utf-8") as f:
        for p1, p2 in merges:
            # 同样转换 p1 和 p2
            s1 = "".join(byte_encoder[b] for b in p1)
            s2 = "".join(byte_encoder[b] for b in p2)
            f.write(f"{s1} {s2}\n")


def main():
    input_path = "data/TinyStoriesV2-GPT4-train.txt"  # 你的原始文本路径
    vocab_size = 10000  # 作业要求的词表大小
    # input_path = "data/owt_train.txt"
    # input_path = "data/chinese.txt"
    # vocab_size = 1000 # 作业要求的词表大小

    special_tokens = ["<|endoftext|>"]
    output_dir = "data/TinyStoriesV2-GPT4-train"

    print(f"开始训练 BPE 分词器 (目标词表大小: {vocab_size})...")
    print("这可能需要几分钟，具体取决于你的 CPU 速度和倒排索引的效率。")

    # 调用你之前写好的逻辑
    vocab, merges = train_bpe(input_path, vocab_size, special_tokens)

    # 保存结果
    save_tokenizer_files(vocab, merges, output_dir)


if __name__ == "__main__":
    main()