import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from board import Board, FAINT

OUT = Path(__file__).resolve().parents[2] / "static" / "img" / "bits-llm"
BOARDS = {}


def board(name):
    def deco(fn):
        BOARDS[name] = fn
        return fn
    return deco


@board("embeddings-token-lookup")
def token_lookup():
    b = Board(1160, 650, "From text to the input matrix",
              "Tokenizer, embedding layer, position: what the transformer receives")
    b.group(20, 95, 1120, 215, "Input preparation", "blue")
    text = b.card(40, 150, 200, None, "Text", ["fox jumps over dog"], "grey")
    ids = b.card(280, 150, 220, None, "Token IDs", ["[2, 3, 5, 1]", "from the tokenizer"], "blue")
    look = b.card(540, 150, 290, None, "Embedding layer", ["lookup in E", "E is |V| x d", "toy: 6 x 3, trainable"], "teal")
    xin = b.card(870, 150, 250, None, "Input X", ["n x d = 4 x 3", "plus position vectors", "goes to the transformer"], "purple")
    b.arrow(text.right(), ids.left(), label="tokenize")
    b.arrow(ids.right(), look.left(), label="row k")
    b.arrow(look.right(), xin.left())

    b.group(20, 340, 1120, 290, "Embedding space (2 dimensions: animal, not animal)", "orange")
    b.table(50, 395, [110, 110, 130], [
        ["word", "animal", "not animal"],
        ["cat", "0.90", "0.10"],
        ["dog", "0.80", "0.20"],
        ["puppy", "0.95", "0.05"],
        ["apple", "0.10", "0.90"],
        ["banana", "0.05", "0.95"],
    ], header_color="orange", size=13)
    b.card(450, 395, 330, None, "Close together", ["cat, dog, puppy: cosine 0.991 to 0.998",
                                                   "apple, banana: cosine 0.998"], "green", align="left")
    b.card(450, 505, 330, None, "Far apart", ["cat and apple: cosine 0.220", "dog and banana: cosine 0.293"],
           "red", align="left")
    b.card(820, 395, 300, None, "An embedding is", ["a vector of numbers", "that captures meaning", "learned during training"],
           "yellow")
    return b


@board("embeddings-add-position")
def add_position():
    b = Board(1160, 560, "fox jumps over fox: the same word twice",
              "The token row is identical, the position vector is not")
    b.text(580, 108, "d = 4, rows of E picked by IDs [2, 3, 5, 2]", 14, "blue", "700")
    b.table(30, 125, [92, 105, 105, 105, 105], [
        ["slot", "E row 1", "E row 2", "E row 3", "E row 4"],
        ["0 fox", "0.4681", "-0.1577", "1.4437", "0.2660"],
        ["1 jumps", "0.1665", "0.8744", "-0.1435", "-0.1116"],
        ["2 over", "0.6181", "-0.4128", "-0.8411", "-2.3160"],
        ["3 fox", "0.4681", "-0.1577", "1.4437", "0.2660"],
    ], header_color="blue", size=13)
    b.table(640, 125, [92, 105, 105, 105, 105], [
        ["slot", "p 1", "p 2", "p 3", "p 4"],
        ["0", "0.0000", "1.0000", "0.0000", "1.0000"],
        ["1", "0.8415", "0.5403", "0.0100", "1.0000"],
        ["2", "0.9093", "-0.4161", "0.0200", "0.9998"],
        ["3", "0.1411", "-0.9900", "0.0300", "0.9996"],
    ], header_color="purple", size=13)
    b.group(20, 335, 1120, 205, "x_i = E[id_i] + p_i", "teal")
    b.table(50, 385, [92, 105, 105, 105, 105], [
        ["slot", "x 1", "x 2", "x 3", "x 4"],
        ["0 fox", "0.4681", "0.8423", "1.4437", "1.2660"],
        ["3 fox", "0.6092", "-1.1477", "1.4737", "1.2656"],
    ], header_color="teal", size=13)
    b.card(650, 385, 460, None, "Same token, different input", [
        "Before adding position, both foxes are identical.",
        "After adding it, the two rows differ by",
        "[0.1411, -1.9900, 0.0300, -0.0004]"], "yellow", align="left")
    return b


def main(names):
    for name in names or list(BOARDS):
        path = BOARDS[name]().save(OUT / f"{name}.svg")
        print(path.relative_to(OUT.parents[2]))


if __name__ == "__main__":
    main(sys.argv[1:])
