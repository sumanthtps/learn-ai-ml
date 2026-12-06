from pathlib import Path

from board import Board

OUT = Path(__file__).resolve().parents[2] / 'static/img/bits-llm-ram-s6'


def phases():
    b = Board(820, 275, 'One prompt, two kinds of work')
    a = b.card(28, 82, 218, 120, 'Known together', ['Is apple a fruit?', 'Every prompt position', 'already has an input.'], 'blue', size=14)
    c = b.card(302, 82, 215, 120, 'Prefill', ['Process the prompt.', 'Save keys and values.', 'Predict a first token.'], 'teal', size=14)
    d = b.card(573, 82, 218, 120, 'Decode', ['Read the saved prefix.', 'Process the new token.', 'Predict the next one.'], 'orange', size=14)
    b.arrow(a.right(), c.left())
    b.arrow(c.right(), d.left())
    b.text(410, 243, 'The next decode step can begin only after the previous choice is known.', 15)
    return b


def cache():
    b = Board(820, 304, 'Follow the query for “sat”', 'Only the last row is new. All three rows take part in attention.')
    b.table(36, 96, [130, 138, 142, 142, 196], [
        ['Position', 'Query', 'Key', 'Value', 'At this step'],
        ['The', '[1, 0]', '[1, 1]', '[2, 0]', 'Read old K and V'],
        ['cat', '[0, 1]', '[0, 1]', '[1, 1]', 'Read old K and V'],
        ['sat', '[1, 1]', '[1, 2]', '[3, 1]', 'Append K and V'],
    ], size=15, row_h=39)
    b.text(410, 278, 'Dot products for the current query: 2, 1, 3. Then scale, softmax and mix V.', 14)
    return b


def draft():
    b = Board(820, 270, 'One target pass checks a draft', 'Prefix: The cat sat on')
    a = b.card(28, 102, 216, 94, 'the', ['The target gives it', 'enough mass. Keep it.'], 'teal', size=14)
    c = b.card(302, 102, 216, 94, 'mat', ['Reject chance 0.40.', 'Draw 0.25: replace.'], 'orange', size=14)
    d = b.card(576, 102, 216, 94, 'later proposal', ['Scored after “mat”.', 'Discard this suffix.'], 'grey', size=14)
    b.arrow(a.right(), c.left())
    b.arrow(c.right(), d.left())
    b.text(410, 235, 'This round emits “the floor”. The next draft starts after “floor”.', 16, 'blue')
    return b


def residual():
    b = Board(820, 335, 'Where can the replacement come from?')
    b.table(34, 82, [135, 144, 143, 170, 160], [
        ['Token', 'Target p', 'Draft q', 'Surplus', 'Replacement'],
        ['floor', '0.50', '0.20', '0.30', '6/7'],
        ['mat', '0.30', '0.50', '0', '0'],
        ['rug', '0.15', '0.30', '0', '0'],
        ['lawn', '0.05', '0', '0.05', '1/7'],
    ], size=15, row_h=39)
    b.text(410, 305, 'Divide each positive surplus by 0.35. Even “lawn” can now be drawn.', 15)
    return b


def paging():
    b = Board(820, 317, 'Logical neighbours, scattered physical blocks')
    for i, (logical, physical, contents, colour) in enumerate([
        ('Logical 0', 'Physical 7', '0   1   2   3', 'blue'),
        ('Logical 1', 'Physical 1', '4   5   6   7', 'teal'),
        ('Logical 2', 'Physical 5', '8   ·   ·   ·', 'purple'),
    ]):
        y = 76 + 65 * i
        left = b.card(48, y, 172, 43, logical, color=colour, size=14)
        middle = b.card(305, y, 172, 43, physical, color=colour, size=14)
        right = b.card(559, y, 211, 43, contents, color=colour, size=14)
        b.arrow(left.right(), middle.left())
        b.arrow(middle.right(), right.left())
    b.text(410, 285, 'Read in logical order. Only the last allocated block has empty slots.', 15)
    return b


def bridge():
    b = Board(820, 290, 'Which path do the weights cross?', 'Read the capacities and the transfer speeds as different quantities.')
    host = b.card(20, 114, 194, 94, 'Host DRAM', ['Outside the GPU', 'Load the model'], 'grey', size=14)
    device = b.card(310, 114, 197, 94, 'GPU HBM', ['Resident weights', 'Growing KV cache'], 'blue', size=14)
    core = b.card(612, 114, 188, 94, 'On chip', ['SRAM near cores', 'Use each tile'], 'teal', size=14)
    b.arrow(host.right(), device.left())
    b.arrow(device.right(), core.left())
    b.text(260, 96, '64 GB/s', 15, 'grey')
    b.text(560, 96, '2 TB/s', 15, 'orange')
    b.text(706, 231, 'Local: 19 TB/s', 14, 'teal')
    b.text(410, 267, 'With resident weights, the repeated read starts in GPU memory.', 15)
    return b


def allocation():
    b = Board(820, 326, 'Where did the free slots go?')
    b.group(23, 76, 378, 211, 'Inside a reservation', 'orange')
    b.group(419, 76, 378, 211, 'Between reservations', 'blue')
    for x, y, label, colour in [(45,134,'A: live','teal'),(210,134,'A: reserved','orange'),
                                 (440,134,'Free: 8','grey'),(604,134,'B: live','blue')]:
        b.card(x,y,150,55,label,color=colour,size=14)
    b.text(212,221,'A owns the unused slots.',14)
    b.text(212,248,'B cannot allocate them.',14)
    b.text(608,221,'A free hole is too small',14)
    b.text(608,248,'for a long contiguous request.',14)
    b.text(410,312,'Fixed-size KV blocks let a request take the next free block when it grows.',14)
    return b


def verification():
    b = Board(820, 318, 'What does one verification pass really score?')
    b.table(27,75,[123,431,210],[
        ['Position','Condition on these words','Score this guess'],
        ['First','The capital of France is','Paris'],
        ['Second','The capital of France is Paris','.'],
        ['Third','The capital of France is Paris .','Which'],
        ['Fourth','The capital of France is Paris . Which','is'],
    ],size=15,row_h=38)
    b.text(410,292,'Every row has a different prefix. All four prefixes are known before the pass.',14)
    return b


def weights():
    b = Board(820, 270, 'Can the weights and cache fit together?')
    b.card(25,83,369,120,'7 billion weights',['2 bytes each → 14 GB','Add 2 GB of KV → 16 GB','One 40 GB card has room.'],'teal',size=16)
    b.card(426,83,369,120,'175 billion weights',['2 bytes each → 350 GB','Add 9 GB of KV → 359 GB','Four 80 GB cards give 320 GB.'],'blue',size=16)
    b.text(410,239,'Five 80 GB cards give 400 GB in total, before buffers and communication.',15)
    return b


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for make in [phases, cache, draft, residual, paging, bridge, allocation, verification, weights]:
        make().save(OUT / (make.__name__ + '.svg'))
