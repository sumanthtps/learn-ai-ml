from pathlib import Path

from board import Board

ROOT = Path(__file__).resolve().parents[2] / 'static/img'
OUT7 = ROOT / 'bits-llm-ram-s7'
OUT8 = ROOT / 'bits-llm-ram-s8'


def where_the_loss_lives():
    b = Board(840, 300, 'Where does the approximation live?', 'Four ideas from one class. Only some of them change the answer.')
    b.card(24, 86, 190, 140, 'FlashAttention', ['Same numbers,', 'different memory trips.', 'EXACT'], 'green', size=14)
    b.card(230, 86, 190, 140, 'MQA and GQA', ['Fewer K and V sets,', 'chosen at training.', 'A different model'], 'blue', size=14)
    b.card(436, 86, 190, 140, 'MLA', ['K and V rebuilt', 'from a small latent.', 'A different model'], 'purple', size=14)
    b.card(642, 86, 174, 140, 'Quantisation', ['Weights rounded', 'to fewer bits.', 'APPROXIMATE'], 'orange', size=14)
    b.text(420, 262, 'Attention is computed exactly inside GQA, MQA and MLA. The model itself is what changed.', 14)
    return b


def online_steps():
    b = Board(840, 300, 'Online softmax on scores 2, 1, 3', 'Values [2, 0], [1, 1], [3, 1]. Running maximum m, running sum l, running weighted sum o.')
    b.table(24, 84, [160, 70, 110, 200, 260], [
        ['After key', 'm', 'l', 'o (weighted sum)', 'Note'],
        ['1 (score 2)', '2', '1.0000', '[2.0000, 0.0000]', 'first key sets m'],
        ['2 (score 1)', '2', '1.3679', '[2.3679, 0.3679]', 'adds e^-1 = 0.3679'],
        ['3 (score 3)', '3', '1.5032', '[3.8711, 1.1353]', 'max rose: old parts x e^-1'],
    ], size=15, row_h=38)
    b.text(420, 262, 'Final o / l = [2.5752, 0.7553], the same as the usual softmax.', 15, 'green')
    return b


def kd_vs_spec():
    b = Board(840, 300, 'Two big-and-small model ideas, not to be confused', 'Both use a large and a small model. Their jobs are opposite.')
    b.card(24, 84, 390, 160, 'Speculative decoding (Session 6)', ['Small model drafts tokens.', 'Large model checks them at serve time.', 'Both models stay in use.', 'Output matches the large model.'], 'teal', size=14)
    b.card(426, 84, 390, 160, 'Knowledge distillation', ['Large teacher answers many prompts.', 'Prompts and answers train a small student.', 'Only the student is served.', 'Output is close, not identical.'], 'orange', size=14)
    return b


def quant_memory():
    b = Board(840, 320, 'Weights of a 7 billion parameter model', 'Bytes per weight times 7 billion.')
    b.table(120, 84, [180, 160, 280], [
        ['Format', 'Bits per weight', 'Weight memory'],
        ['FP32', '32', '28 GB'],
        ['FP16 or BF16', '16', '14 GB'],
        ['INT8', '8', '7 GB'],
        ['INT4', '4', '3.5 GB'],
    ], size=15, row_h=36)
    b.text(420, 296, 'Weights only. The KV cache and activations come on top.', 14)
    return b


def weight_tying():
    b = Board(840, 300, 'Weight tying: one matrix, used twice', 'Vocabulary V = 50,000. Model width d = 4,096.')
    a = b.card(24, 90, 230, 110, 'Embedding E', ['V x d = 50,000 x 4,096', 'one row per token'], 'blue', size=14)
    c = b.card(305, 90, 230, 110, 'Transformer blocks', ['hidden state h', '[1 x d] = [1 x 4,096]'], 'grey', size=14)
    d = b.card(586, 90, 230, 110, 'Unembedding E^T', ['d x V = 4,096 x 50,000', 'logits u: 1 x 50,000'], 'orange', size=14)
    b.arrow(a.right(), c.left())
    b.arrow(c.right(), d.left())
    b.text(420, 236, 'Untied: two matrices, 204.8 M + 204.8 M = 409.6 M weights.', 15)
    b.text(420, 262, 'Tied: one matrix stored, 204.8 M weights. Saving: 204.8 M.', 15, 'green')
    return b


def mha_shapes():
    b = Board(840, 300, 'Shapes through multi-head attention', 'N = 6 tokens, d = 768, h = 12 heads, d_k = 64.')
    c1 = b.card(14, 92, 150, 100, 'Input X', ['[6 x 768]'], 'blue', size=14)
    c2 = b.card(190, 92, 170, 100, 'Per head', ['Q, K, V: [6 x 64]', 'W: [768 x 64]'], 'teal', size=14)
    c3 = b.card(386, 92, 170, 100, '12 heads', ['each output', '[6 x 64]'], 'purple', size=14)
    c4 = b.card(582, 92, 110, 100, 'Concat', ['[6 x 768]'], 'orange', size=14)
    c5 = b.card(716, 92, 110, 100, 'x W_O', ['[768 x 768]', '= [6 x 768]'], 'green', size=13)
    for p, q in [(c1, c2), (c2, c3), (c3, c4), (c4, c5)]:
        b.arrow(p.right(), q.left())
    b.text(420, 236, 'Output shape equals input shape. Total cost 12 x 6^2 x 64 = 27,648 = 6^2 x 768.', 15)
    return b


def prefill_decode():
    b = Board(840, 320, 'Prefill and decode, one model, one GPU', 'Weight streaming 2 us per pass, arithmetic 1 us per token, 6 tokens.')
    b.card(24, 86, 390, 130, 'Prefill: six tokens in one pass', ['Stream weights once: 2 us', 'Arithmetic: 6 x 1 = 6 us', 'Arithmetic / streaming = 3.0', 'Compute-bound'], 'green', size=14)
    b.card(426, 86, 390, 130, 'Decode: one token per pass', ['Stream weights six times: 12 us', 'Arithmetic: 6 x 1 = 6 us', 'Arithmetic / streaming = 0.5', 'Memory-bandwidth-bound'], 'orange', size=14)
    b.text(420, 256, 'Same weights, same chip. The number of tokens per weight stream decides the limit.', 15)
    return b


def topk_topp():
    b = Board(840, 330, 'Top-k and top-p on two distributions', 'k = 3 and p = 0.80 in both cases.')
    b.card(24, 84, 390, 150, 'Sharply peaked: 0.85, 0.08, 0.04, ...', ['Top-k (k = 3) keeps 3 tokens.', 'Top-p (p = 0.80) keeps 1: 0.85 >= 0.80.', 'Top-p is more restrictive.'], 'blue', size=14)
    b.card(426, 84, 390, 150, 'Flat: ten tokens at 0.10 each', ['Top-k (k = 3) keeps 3 tokens.', 'Top-p (p = 0.80) keeps 8: 8 x 0.10 = 0.80.', 'Top-k is more restrictive.'], 'orange', size=14)
    b.text(420, 272, 'A fixed count (k) ignores the shape. A fixed probability mass (p) follows it.', 15)
    return b


def stop_limit():
    b = Board(840, 290, 'Two limits on a generation', 'Context window 4,096. Prompt 2,400. max_new_tokens 1,800.')
    b.card(24, 84, 390, 110, 'User limit', ['max_new_tokens = 1,800'], 'blue', size=15)
    b.card(426, 84, 390, 110, 'Window limit', ['4,096 - 2,400 = 1,696'], 'orange', size=15)
    b.text(420, 232, 'Maximum new tokens = min(1,800, 1,696) = 1,696. The window limit is binding.', 16, 'green')
    return b


def bpe_merges():
    b = Board(840, 300, 'Byte-pair encoding on a five-word corpus', 'Counts: hug 10, pug 5, pun 12, bun 4, hugs 5. Start from single characters.')
    b.table(40, 84, [160, 260, 300], [
        ['Merge', 'Best pair and its count', 'Words after the merge'],
        ['1', '(u, g) = 20', 'h ug, p ug, p u n, b u n, h ug s'],
        ['2', '(u, n) = 16', 'h ug, p ug, p un, b un, h ug s'],
        ['3', '(h, ug) = 15', 'hug, p ug, p un, b un, hug s'],
    ], size=14, row_h=38)
    b.text(420, 262, 'Repeat until the vocabulary reaches the target size.', 14)
    return b


if __name__ == '__main__':
    OUT7.mkdir(parents=True, exist_ok=True)
    OUT8.mkdir(parents=True, exist_ok=True)
    for make in [where_the_loss_lives, online_steps, kd_vs_spec, quant_memory]:
        make().save(OUT7 / (make.__name__.replace('_', '-') + '.svg'))
    for make in [weight_tying, mha_shapes, prefill_decode, topk_topp, stop_limit, bpe_merges]:
        make().save(OUT8 / (make.__name__.replace('_', '-') + '.svg'))
