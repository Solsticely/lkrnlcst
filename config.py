import numpy as np
import random as rng
import os
from lazy import Lazy
import math


TY = np.float32
DAT_IN_PATH = "in.dat"
DAT_OUT_PATH = "out.dat"
AUD_IN_PATH = "in.wav"
AUD_OUT_PATH = "out.wav"
HZ = 44100  # samples per second
WIN_SIZE = HZ//50  # Window size, samples
WIN_ROFF = (4*WIN_SIZE)//9  # Window rolloff size, samples
WIN_ROLL = WIN_SIZE - WIN_ROFF
KHZ = HZ // 1000
AUD_SAMPWIDTH = 4  # 32 bits. will be signed
# Should be the smallest size of int greater than or equal to AUD_SAMPWIDTH bytes
AUD_NPTYPE = np.int32
MIN = -2**(8*AUD_SAMPWIDTH-1)
MAX = 2**(8*AUD_SAMPWIDTH-1)-1

assert WIN_ROFF * 2 < WIN_SIZE, "window rolloff is bigger than window size"

seed = 0x1507681e975e8d2ffa0a
rng = rng.Random(seed)


# Profile
class Profile:
    def __init__(self):
        # frequency modulation will have base FM_BASE, and can encode from 0 to FM_BASE
        self.FM_BASE = 2
        self.TOTAL_MINHZ = 500
        self.TOTAL_MAXHZ = 11000
        # allow 10% error by wow&flutter and battery voltage.
        self.TBC_ERR_AMT = .03
        
        # Since writing is the operation that limits min and max frequencies,
        # we can forego adding a boundary to the top of the TBC frequency, as
        # reading from the magnetic tape will allow higher frequencies.
        self.TBC_FREQ = self.TOTAL_MAXHZ
        self.TBC_HIGH = self.TBC_FREQ * (1+self.TBC_ERR_AMT)
        self.TBC_LOW = self.TBC_FREQ * (1-self.TBC_ERR_AMT)

        # The frequency boundaries for valid data frequencies
        self.MIN_AUDIOFREQ = self.TOTAL_MINHZ
        self.MAX_AUDIOFREQ = self.TBC_LOW / (1+self.TBC_ERR_AMT)

        # represents how long a certain frequency should last. is modified more.
        # 1 full cycle at the minimum frequency
        self.MIN_FREQTIME = 1/self.TOTAL_MINHZ

        # 37.5 milliseconds minimum +- wow & flutter error
        # self.MIN_FREQTIME = max((1+self.TBC_ERR_AMT)*.0375, self.MIN_FREQTIME)

        # rounded up to a whole # of windows, for convenience's sake (and for
        # ability to test what happens when wow & flutter makes windows fall
        # between chunks)
        self.MIN_FREQTIME = math.ceil(self.MIN_FREQTIME / (WIN_SIZE/HZ))*(WIN_SIZE/HZ)

        self.WIN_SIZE = round(self.MIN_FREQTIME * HZ)

        # -- Do DFT spacing calculations --
        # minimum DFT bin spacing when encoding
        self.DFT_BIN_DELTA = 2
        # actual spacing is calculated as:
        # last_freq * DELTA_MULT + bin2hz(hz2bin(last_freq) + DELTA)
        # and rounded to nearest bin during actual encoding & decoding
        # bin spacings are actually bin indexes for a window size of WIN_SIZE
        from util import dat2dftsz, bin2hz, a_hz2bin
        self.dft_size = round(dat2dftsz(self.MIN_FREQTIME * HZ))
        self.bin_spacings = self.get_spacings()
        self.bin_bounds = [round(a_hz2bin(self.MIN_AUDIOFREQ, self.MIN_FREQTIME*HZ, HZ))-2]+list((self.bin_spacings+np.roll(self.bin_spacings, 1))/2)[1:]+[round(a_hz2bin(self.TBC_LOW, self.MIN_FREQTIME*HZ, HZ))]
        self.freq_spacings = np.array([bin2hz(i, self.dft_size, HZ) for i in self.bin_spacings], dtype=TY)
        self.freq_bounds = np.array([bin2hz(i, self.dft_size, HZ) for i in self.bin_bounds], dtype=TY)
        self.bin_bounds = [int(i) for i in self.bin_bounds]
        self.bin_count = len(self.bin_spacings)

        # What to multiply DFT amplitude by
        self.DFT_BIN_MULT = .5
        self.DFT_AMP_MUL = self.get_dft_amp_mul()

    def get_dft_amp_mul(self):
        from util import ttf
        from modulate import Phaser
        # bins = np.arange(starting_bin, ending_bin+1, C.P.DFT_BIN_DELTA, dtype=np.int16)
        max_vol_dft = np.zeros(self.dft_size)
        max_vol_sc = math.ceil(self.WIN_SIZE)
        alter = -1
        accum = 2
        for i in self.bin_spacings:
            accum = accum * 25519 + i
            accum &= 0xffff
            accum ^= accum >> 5
            rng_scramble_bit = (accum & 1) * 2 - 1
            rng_scramble_bit *= (alter := -alter)
            max_vol_dft[i] = self.DFT_BIN_MULT * rng_scramble_bit
        max_vol = ttf(max_vol_dft, max_vol_sc) + Phaser(self.TBC_FREQ).emit(max_vol_sc)
        amp_mul = 0.8 / np.max(np.abs(max_vol))

        return amp_mul

    def get_spacings(self):
        from util import a_hz2bin
        win_size = round(self.MIN_FREQTIME * HZ / 2)
        # dft_size = self.dft_size

        # def increment_freq(freq):
        #     return freq * self.DFT_BIN_DELTA_MULT + bin2hz(a_hz2bin(freq, win_size, HZ)+self.DFT_BIN_DELTA, dft_size, HZ)

        # def increment_index(index):
        #     return a_hz2bin(increment_freq(bin2hz(index, dft_size, HZ)), win_size, HZ)

        # spacings = []
        # last_spacing = a_hz2bin(self.MIN_AUDIOFREQ, win_size, HZ)
        # max_bin = a_hz2bin(self.MAX_AUDIOFREQ, win_size, HZ)

        # while True:
        #     next_spacing = increment_index(last_spacing)
        #     next_spacing_rounded = round(next_spacing)
        #     if next_spacing_rounded >= max_bin:
        #         break
        #     spacings.append(next_spacing_rounded)
        #     last_spacing = next_spacing
        spacings = np.arange(
            math.ceil(a_hz2bin(self.MIN_AUDIOFREQ, win_size, HZ)),
            math.floor(a_hz2bin(self.MAX_AUDIOFREQ, win_size, HZ)),
            round(self.DFT_BIN_DELTA)
        ) * 2

        return spacings


P = Lazy(Profile)

class ErrorCorrection:
    def __init__(self):
        # Galois field properties
        from galois2n import Galois2N
        from galoispn import GaloisPN
        import mathutils as M
        self.GF_PRIME = P.FM_BASE

        assert self.GF_PRIME == 2, "Only binary error correction implemented"
        # size NEEDS to match conway polynomial
        self.GF_SIZE = 8
        # Alphabet size is GF_PRIME ** GF_SIZE

        gf_tuple = (self.GF_PRIME, self.GF_SIZE)
        if gf_tuple == (2,409):
            self.CONWAY_POLY = 0b10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000010101001
        elif gf_tuple == (2,96):
            self.CONWAY_POLY = 0b1000000000000000000000000000000001011100001000100010100010010001100010001101111011110101111011101
        elif gf_tuple == (2,64):
            self.CONWAY_POLY = 0b10000000000000000000000000000001001000111111101000011110010110111
        elif gf_tuple == (2,32):
            self.CONWAY_POLY = 0b100000000000000110010100010101111
        elif gf_tuple == (2,16):
            self.CONWAY_POLY = 0b10000000000101101
        elif gf_tuple == (2,8):
            self.CONWAY_POLY = 0b100011101
        elif gf_tuple == (3,8):
            self.CONWAY_POLY = 100210222
        else:
            raise NotImplementedError("Need to change conway polynomial!")
            # For a great list see:
            # https://www.math.rwth-aachen.de/~Frank.Luebeck/data/ConwayPol/index.html

        if self.GF_PRIME == 2:
            self.gf = Galois2N(self.GF_SIZE, self.CONWAY_POLY)
        elif 3 <= self.GF_PRIME <= 10:
            self.CONWAY_POLY = [int(i) for i in str(self.CONWAY_POLY)][::-1]
            self.gf = GaloisPN(self.GF_PRIME, self.GF_SIZE, self.CONWAY_POLY)
        else:
            assert False, "how?"
            
        # Error correction properties
        # Interleaving count describes how many different encoded chunks should
        # be interleaved (for burst error resiliency)
        self.INTERLEAVING_COUNT = 4
        # How much error should be corrected?
        ACCEPTABLE_ERROR_RATE = 1/16

        # Reed-Solomon code properties
        # Block size
        # self.rs_msg_sz = self.GF_PRIME ** self.GF_SIZE - 1
        # DEPRECATED!
        self.rs_blk_sz = len(P.bin_spacings)
        self.rs_msg_sz = round(math.floor(self.rs_blk_sz/(ACCEPTABLE_ERROR_RATE+1)))
        assert self.rs_msg_sz > 2
        self.rs_seq_pows = [self.gf.alpha() ** i for i in range(self.rs_blk_sz)]
        self.rs_seq_pow_pows = [[i**j for j in range(self.rs_msg_sz)] for i in self.rs_seq_pows]
        self.rs_max_err_sz = (self.rs_blk_sz - self.rs_msg_sz) >> 1
        
        self.poly = M.DynPoly(self.gf.zero(), self.gf.one())

        self.rs_gao_poly = self.poly.one()
        for i in self.rs_seq_pows:
            self.rs_gao_poly *= self.poly.new([-i, self.gf.one()])

E = Lazy(ErrorCorrection) # DEPRECATED!

opt_level: int = 0

class EccBitstream:
    def __init__(self):
        import galois
        ERROR_RATE = 1/16

        # Do not correct errors
        self.disable_ecc: bool = {None:False,"0":False,"1":True}[os.environ.get("LKRNLCST_NOECC")]

        # Reed solomon settings
        self.rs_blk_size: int = E.GF_PRIME ** E.GF_SIZE - 1
        self.rs_msg_size: int = round(self.rs_blk_size / (ERROR_RATE+1) - .5)
        # We're using an erasure code here.
        # Block sizes are rounded up to a power of two minus one, since pypi.galois
        # only implements reed solomon codes in successive powers of two.
        self.rs_alphabet_bitcount: int = round(math.log2(self.rs_blk_size)+.5)
        actual_rs_blk_size: int = (1<<self.rs_alphabet_bitcount) - 1
        self.rs_distance: int = self.rs_blk_size - self.rs_msg_size + 1
        # Warm up galois field.
        # TODO: set up optimisation settings where we replace python-calculate with
        # jit-lookup or even jit-calculate for devices that are efficient enough.
        # breakpoint()
        compile_mode = {0: 'python-calculate',1:'jit-calculate',2:'jit-lookup'}[min(opt_level,2)]
        self.gf: galois.GF = galois.GF(2, self.rs_alphabet_bitcount, compile=compile_mode)
        self.rs: galois.ReedSolomon = galois.ReedSolomon(actual_rs_blk_size, d=self.rs_distance)
        assert self.rs.field is self.gf

        # Wire format settings
        self.page_row_count: int = P.bin_count - 2
        self.page_col_count: int = self.rs_blk_size * self.rs_alphabet_bitcount
        self.empty_page_col: np.ndarray = np.zeros(self.page_row_count, dtype=np.uint8)  # TODO: review dtypes
        self.empty_page_row: np.ndarray = np.zeros(self.page_col_count, dtype=np.uint8)  # TODO: review dtypes


def set_opt_level(new: int) -> None:
    global opt_level
    assert new in [-3,-2,-1,0,1,2,3,4]
    if new < 0:
        os.environ["NUMBA_DISABLE_JIT"] = "1"
        new = -new-1
    if new > 3:
        os.environ["NUMBA_OPT"] = "max"
    else:
        os.environ["NUMBA_OPT"] = str(new)
    # os.environ["NUMBA_DEBUG_CACHE"] = "1"
    opt_level = new


def warm_up(new_opt_level: int) -> None:
    set_opt_level(new_opt_level)
    print(f"Warming up...\nOptimisation level: {opt_level}/3")
    unused = []
    
    print("Loading Galois Package...")
    import galois
    unused.append(galois)
    
    print("Building Reed-Solomon galois field...")
    unused.append(B.page_row_count)

    print("Compiling (w/numba) Reed-Solomon codec functions...")
    unused.append(B.rs.decode(B.rs.encode(np.zeros(B.rs_msg_size,dtype=np.uint8)))) # TODO: rethink dtypes

    print("DONE Warming up!",str(unused)[0][:0])
    print()


B = Lazy(EccBitstream)

class Distortion:
    # allow 10% random change in distortion config every run
    DIST_ALTR = .1

    def a(self, x): return ((2*rng.random()-1) * self.DIST_ALTR + 1) * x

    def __init__(self):
        # noise in distortion, amplitude
        self.DIST_NOISE_AMP = self.a(.1)
        # periodic brownian noise variance, can change by 10%
        self.DIST_NOISE_VIB = self.a(.1)
        # brownian noise in time base distortion, 5%
        self.DIST_TBC_BROWN_AMT = self.a(.05)
        # time base distortion maximum variance, includes brown noise and vibrato (18%)
        self.DIST_TBC_MAX = .18


D = Distortion()
