import config as C
import util as U
from tqdm import tqdm
import numpy as np

# import math
# import mathutils as M

# Tuning considerations:
# --*---
# Type I cassette tape SNR source: https://en.wikipedia.org/wiki/Compact_Cassette_tape_types_and_formulations
# ~57 to 60 dBA. We'll go for 54 dBA
# Recording onto a cassette induces its own SNR. This site https://www.jaredrester.com/choosing-a-cassette-deck/
# recommends that a good cassette deck has a SNR of >55 dBA. But I'm just using a
# cheap shitty walkman to record, so maybe a SNR of ~45 to 52 dBA is a good idea?
# Maybe that's too low....
# We're not A-weighing the SNR as this is not for human audibility but for data
# storage.
# --*--
# Cassette audible freq range? I'm going for 500-11000 Hz, but this may be too
# limited.

# ECC design:
# The resulting data is modulated in *pages*. Each page is an n×m matrix of bits (trits?)
# Each row of the page is a message encoded using reed-solomon-coding.
#
# The spectrogram looks like
#
# SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS··· <- Sync signal
#
# AAaAaAaAaA=aAaaaAAAAA=aAaAaAAAaA=AaAaAaaaAAA=AaaAaAaAAAa=AaAaAaAaAa=aaAAAAAaa··· <- Data lines
# BBBBbbBbBb=BBBbBbBbBb=bBbbbBBBBB=bBBBbBbBbBb=bbbBBBBBbbB=BbBBBbBbBb=BbBbBbbbB··· <-
# cCcCCCcCcC=cCcCcCcccC=CCCccCcCcC=CcCcCcCcCcc=CCCCCccCCCc=cCcCcCcCcc=cCCCCCccc··· <-
# DDdDdDdDdD=dDdddDDDDD=ddDdDdDDDd=dDdDdDdDdDD=DDddDdDDDDd=dDdDdDdDdd=dDDDDDddD··· <-
# ··········=··········=··········=···········=···········=··········=············ <-
# \--------/ \--------/ ···
#   page 1     page 2

# Or alternatively, when shuffling rows
# SSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSSS··· <- Sync signal
#
# ADcBaDcbaD=BAdCBADcBA=CBadcBADcB=dcBadcbadcb=DCbADcBADCB=dCBadadCBa=cbADCbAdc··· <- Data lines
# BAdCbAdCBA=cBadcbADcb=dCbADCBADC=ADCBADCBADc=ADCBadcBADc=ADcBAbADcb=dCBADCbaD··· <-
# cBaDCbaDcb=dCBadCBADC=adCbadcBad=badcbadcbAD=badCBADCbAd=BadCBCBadc=aDCbADcba··· <-
# DCBAdCBAdC=aDcbaDcbAD=bADcbADCBA=CBADCBaDCBA=CbadCBaDCba=cbADcDcbAd=BaDCBAdcB··· <-
# ··········=··········=··········=···········=···········=··········=············ <-
# \--------/ \--------/ ···
#   page 1     page 2

# Blip:
#   --SSSSS--
#      Bias/Sync frequency
#   =-AAaAa-= =-BbBBb-= =-CcCCc-= =-dDdDd-= etc
#      Reed-solomon blocks
#   ----=----
#      Page boundary

# Each reed solomon block being a *row* as opposed to a column helps make recovery
# possible if one whole column gets corrupted. # TODO: maybe we can interleave
# pages too, to make pagegroups/books like CD/DVD CIRC coding, to help with burst
# whole-column errors.
# TODO: maybe also rotate the data lines, so in case of a persistent single
# frequency band / bin corruption we can correct 

# Since data is stored column-by-column, we need to further stripe the data (stripe
# as in how RAID storage does it) to pass to the modem. So the final data would be
# passed like --====ABcDAbCdAbCdAbCDaBcD====ABcD-- as opposed to --=AaAaaA=BbBbbB=--

# def reed_solomon_encoder(instream: U.ChunkEater) -> U.ChunkEater:
#     def generator(instream: U.ChunkEater):
#         while not instream.is_eof:

#     return U.ChunkEater(generator(instream), C.B.empty_page_row)

def encode(instream: U.ChunkEater) -> np.ndarray:
    # instream = reed_solomon_encoder(instream)
    while not instream.is_eof:
        for column in encode_interleave_pages(instream):
            yield column

def decode(columns: U.ChunkEater) -> np.ndarray:
    while not columns.is_eof:
        for message in decode_interleave_pages(columns):
            yield message


# Encodes a book, which is a series of pages whose columns are interleaved.
# Books roll columns
def encode_interleave_pages(instream: U.ChunkEater) -> np.ndarray:
    columns = np.ndarray((C.B.book_page_count * C.B.page_col_count, C.B.page_row_count), dtype=np.uint8) # TODO: review dtypes
    for page in range(C.B.book_page_count):
        for col_inx, column in enumerate(encode_page(instream)):
            columns[page*C.B.page_col_count+col_inx] = column

    columns = interleave(columns, C.B.page_col_count)

    for col_inx, column in enumerate(columns):
        columns[col_inx] = np.roll(column, (col_inx%C.B.page_row_count))

    for col in columns:
        yield col


def decode_interleave_pages(columns_in: U.ChunkEater) -> np.ndarray:
    columns = np.ndarray((C.B.book_page_count * C.B.page_col_count, C.B.page_row_count), dtype=np.uint8) # TODO: review dtypes
    for col_inx in range(C.B.book_page_count * C.B.page_col_count):
        columns[col_inx] = columns_in.next()

    # Columns are rolled AFTER interleaving, so we have to unroll BEFORE
    for col_inx, column in enumerate(columns):
        columns[col_inx] = np.roll(column, -(col_inx%C.B.page_row_count))

    columns = interleave(columns, -C.B.page_col_count)

    for page_inx in range(C.B.book_page_count):
        page = columns[page_inx*C.B.page_col_count:(page_inx+1)*C.B.page_col_count]
        for message in decode_page(page):
            yield message


def encode_page(rows: U.ChunkEater) -> np.ndarray:
    for column in page_codec(rows, True):
        yield column


def decode_page(columns: np.ndarray) -> np.ndarray:
    for row in page_codec(columns, False):
        yield row


def page_codec(data: U.ChunkEater | np.ndarray, is_encoding: bool) -> np.ndarray:
    """
        Merged implementation of page encoding and coding.

        Since both page encoding and decoding offload actual reed-solomon processing
        to encode_message or decode_message respectively, the operation taking place
        in this function is a very simple table transposition.
    """
    # Variable naming convention: Role of variable in decoding is first
    shape = [C.B.page_col_count, C.B.page_row_count]
    if is_encoding:
        shape = shape[::-1]
    shape = tuple(shape)

    if not is_encoding:
        assert data.shape == shape
        cols_or_rows: np.ndarray = data
        
    else:
        cols_or_rows: np.ndarray = np.ndarray(shape, dtype=np.uint16) # TODO: review dtypes
        for col_or_row_inx in range(shape[0]):
            cols_or_rows[col_or_row_inx] = encode_message(data)

    for col_or_row in cols_or_rows:
        assert len(col_or_row) == shape[1]

    for row_or_col_inx, row_or_col in enumerate(np.transpose(cols_or_rows)):
        yield decode_message(row_or_col) if not is_encoding else row_or_col


def encode_message(instream: U.ChunkEater) -> np.ndarray:
    msg_len = C.B.rs_msg_size * C.B.rs_alphabet_bitcount
    msg = np.ndarray(msg_len, dtype=np.uint8)  # TODO: review dtypes
    is_zero = True
    for i in range(msg_len):
        msg[i] = instream.next()
        is_zero = is_zero and msg[i] == 0
    if is_zero:
        return C.B.empty_page_row
    msg = [*U.bits_to_bytes(msg, C.B.rs_alphabet_bitcount)]
    row = C.B.rs.encode(msg)
    assert len(row) == C.B.rs_blk_size
    row = np.array([*U.bytes_to_bits(row, C.B.rs_alphabet_bitcount)], dtype=np.uint8)  # Appropriate dtype, we're dealing with bits
    assert len(row) == C.B.page_col_count

    return row


def decode_message(block: np.ndarray) -> np.ndarray:
    msg_len = C.B.rs_msg_size * C.B.rs_alphabet_bitcount
    assert len(block) == C.B.page_col_count
    if C.B.disable_ecc or np.all(block == 0):
        return block[:msg_len]

    block = [*U.bits_to_bytes(block, C.B.rs_alphabet_bitcount)]
    msg = C.B.rs.decode(block)
    assert len(msg) == C.B.rs_msg_size
    msg = np.array([*U.bytes_to_bits(msg, C.B.rs_alphabet_bitcount)], dtype=np.uint8)  # Appropriate dtype, we're dealing with bits
    assert len(msg) == msg_len
    return msg


def interleave(data: np.ndarray, stride: int) -> np.ndarray:
    total_count = len(data)
    assert stride != 0 and abs(stride) <= total_count
    interleave_count, remainder = divmod(total_count, abs(stride))
    assert remainder == 0, "Interleaving operation will result in ungrouped excess"

    if stride < 0:
        stride, interleave_count = interleave_count, -stride

    if stride == 1 or stride == total_count:
        return data

    assert 0 < stride < total_count, "Stride calculation bug!"

    newdata = np.ndarray(data.shape, dtype=data.dtype)

    for i in range(interleave_count):
        newdata[i*stride:(i+1)*stride] = data[i::interleave_count]

    return newdata
    

if __name__ == "__main__":
    # Set to 2, 3, 4 for fast decoding, set to -1 for fast iteration
    opt_level = -1
    C.warm_up(opt_level)

    sourcebytes = b"i get mad whenever i see the self driving car from sanfrancisco! "

    data = np.array([*U.bytes_to_bits(sourcebytes, 8)], dtype=np.uint8)  # Appropriate dtype, we're dealing with bits
    columns = []
    data = np.tile(data, 8) # Increase to 1024-8192 if you want to benchmark

    # Encode
    print("Encoding %d bits of data" % (len(data)))
    bar = tqdm(data, desc="decoded data")
    count = 0
    for i in tqdm(encode(U.ChunkEater(bar, 0)), desc="encoded data"):
        columns.append(i)
        count += 1
    bar.close()

    duration = count * C.P.WIN_SIZE/C.HZ
    print("Encoded %d pages, equating to %.2fs of audio" % (count, duration))
    print(f"Target density: {'%.2f'%(len(data)/1024/duration)}Kib/s (kibibit)")

    # Corrupt
    # chance to corrupt this column
    CORRUPT_COL_CHANCE = 0.02
    # chance to corrupt this row
    CORRUPT_ROW_CHANCE = 0.20
    print(end="\nCorrupting codepoints")
    for col_inx, col in enumerate(columns):
        if C.rng.random()>CORRUPT_COL_CHANCE:
            continue
        for row_inx, row in enumerate(col):
            if C.rng.random()>CORRUPT_ROW_CHANCE:
                continue
            # print(end=f" {col_inx},{row_inx}")
            columns[col_inx][row_inx] ^= 1
    print('\n')

    # Decode
    newdata = []
    print("Decoding")
    bar = tqdm(columns, desc="corrupt data")
    for i in tqdm(decode(U.ChunkEater(bar, C.B.empty_page_col)), desc="decoded data"):
        newdata.extend((int(j) for j in i))
    bar.close()
    
    newbytes = bytes(U.bits_to_bytes(newdata, 8, True))
    
    print("Decode result:")
    print(repr(newbytes[:len(sourcebytes)]))
    print("Expected:")
    print(repr(sourcebytes))
