import error_correction as E
import config as C
import util as U
import numpy as np
import pytest
from tqdm import tqdm
import math

TEST_BYTES = b"i get mad whenever i see the self driving car from sanfrancisco! "

# chance to corrupt this column
CORRUPT_COL_CHANCE = 1.00
# chance to corrupt this row
CORRUPT_ROW_CHANCE = 0.01


@pytest.fixture
def warm_up() -> None:
    # Set to 2, 3, 4 for fast decoding, set to -1 for fast iteration
    opt_level = -1
    C.warm_up(opt_level)


@pytest.fixture
def test_bits(warm_up) -> np.ndarray:
    bits = np.array([*U.bytes_to_bits(TEST_BYTES, 8)], dtype=np.uint8)  # Appropriate dtype, we're dealing with bits
    bits = np.tile(bits, round(math.ceil(C.B.chunk_size_bits / len(bits)))+1)
    bits = bits[:C.B.chunk_size_bits]
    assert len(bits) == C.B.chunk_size_bits
    # Increase to 1024-8192 if you want to benchmark
    bits = np.tile(bits, 1)
    return bits


def corrupt_columns(columns: list[np.ndarray]) -> None:
    for col_inx, col in enumerate(columns):
        if C.rng.random()>CORRUPT_COL_CHANCE:
            continue
        for row_inx, row in enumerate(col):
            if C.rng.random()>CORRUPT_ROW_CHANCE:
                continue
            # print(end=f" {col_inx},{row_inx}")
            columns[col_inx][row_inx] ^= 1


def random_columns(count: int) -> list:
    columns = np.ndarray((count, C.B.page_row_count), dtype=np.uint8)

    for column in columns:
        for cell_inx in range(len(column)):
            column[cell_inx] = int(C.rng.random()<.5)

    return columns


def tupl(columns: list[np.ndarray]) -> list[tuple]:
    total = []
    for col in columns:
        total.append(" ".join(str(int(i)) for i in col))
    return '\n'.join(total)


def test_corrupt_columns() -> None:
    orig_columns = random_columns(200)
    columns = orig_columns.copy()
    corrupt_columns(columns)
    assert tupl(columns) != tupl(orig_columns)


def test_col_rolling(warm_up) -> None:
    one_message = [1]*C.B.rs_msg_size*C.B.rs_alphabet_bitcount
    zero_message = [0]*C.B.rs_msg_size*C.B.rs_alphabet_bitcount
    expected_column = np.array([1]+[0]*(C.B.page_row_count-1), dtype=np.uint8)
    page_message = one_message + zero_message * (-1+C.B.page_row_count)
    assert len(page_message) == C.B.rs_alphabet_bitcount*C.B.rs_msg_size * C.B.page_row_count
    encoded = [*E.encode(U.ChunkEater(page_message*C.B.book_page_count,0))]
    for i in range(C.B.rs_msg_size):
        assert tupl([encoded[i]]) == tupl([np.roll(expected_column, i)])


def test_page_interleaving(warm_up) -> None:
    page = [1]*C.B.rs_msg_size*C.B.page_row_count*C.B.rs_alphabet_bitcount
    encoded = np.array([*E.encode(U.ChunkEater(page,0))], dtype=np.uint8)
    expected_col = np.ones(C.B.page_row_count, dtype=np.uint8)
    expected_page = [expected_col]+[0*expected_col]*(C.B.rs_msg_size*C.B.rs_alphabet_bitcount-1)
    expected_page = np.array(expected_page, dtype=np.uint8)
    assert tupl(encoded[:len(expected_page)]) == tupl(expected_page)


def test_full_ecc_integration(warm_up, test_bits) -> None:
    columns = []

    # Encode
    print("Encoding %d bits of data" % (len(test_bits)))
    bar = tqdm(test_bits, desc="decoded data")
    count = 0
    for i in tqdm(E.encode(U.ChunkEater(bar, 0)), desc="encoded data"):
        columns.append(i)
        count += 1
    bar.close()

    duration = count * C.P.WIN_SIZE/C.HZ
    print("Encoded %d pages, equating to %.2fs of audio" % (count, duration))
    print(f"Target density: {'%.2f'%(len(test_bits)/1024/duration)}Kib/s (kibibit)")

    # Corrupt
    print(end="\nCorrupting codepoints")
    corrupt_columns(columns)

    # Decode
    newdata = []
    print("Decoding")
    bar = tqdm(columns, desc="corrupt data")
    for i in tqdm(E.decode(U.ChunkEater(bar, C.B.empty_page_col)), desc="decoded data"):
        newdata.extend((int(j) for j in i))
    bar.close()
    
    newbytes = bytes(U.bits_to_bytes(newdata, 8, True))

    assert repr(newbytes[:len(TEST_BYTES)]) == repr(TEST_BYTES)
