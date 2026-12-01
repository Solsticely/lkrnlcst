import config as C
import util as U
import error_correction as E
import math
import numpy as np
import time
import os
from tqdm import tqdm


class Phaser:
    def __init__(self, hzmin, hzmax=None):
        self.hzadd = hzmin
        self.hzmul = (hzmax or hzmin)-hzmin
        self.ph = C.rng.randint(0, 1024) / 1024
        pass

    def emit(self, samples, freq_value = 0, amp_value = 1):
        """
            freq_value is between zero and one, and blends between hzmin and
            hzmax provided during initialisation.

            amp_value is between whatever you want it to be and whatever else
            you want it to be. it is 10^(10*dB_value)
        """
        inc = (self.hzmul * freq_value + self.hzadd) / C.HZ
        out = (np.array(range(samples), dtype=C.TY) + 1) * inc + self.ph
        out = np.sin(np.pi * 2 * out)
        self.ph += inc * samples
        self.ph -= math.floor(self.ph)

        # TODO: implement amp smoothing or ending at zero
        return out * amp_value


def read_aud_in_as_chunks():
    # assert math.log2(C.P.FM_BASE)-math.floor(math.log2(C.P.FM_BASE)+.0001) < .0001, "FM data modulation base is not a power of two"
    # chunk_bits = round(math.log2(C.P.FM_BASE))
    assert C.P.FM_BASE == 2

    # TODO: make this streaming
    all = None
    with open(C.DAT_IN_PATH, "rb").detach() as file:
        all = file.readall()

    as_bits = tqdm(U.bytes_to_bits(all, 8), desc="Encoding input data")
    with_ecc = tqdm(E.encode(U.ChunkEater(as_bits, 0)), desc="Reading encoded data")
    as_bits = [cell for column in with_ecc for cell in column]
    # as_groups = U.chunk(as_bits, chunk_bits, 0)
    # as_chunks = [sum([i[j] * 2**j for j in range(chunk_bits)]) for i in as_groups]
    # as_chunks = [int("".join(str(j) for j in i), 2) for i in as_groups]
    # as_floats = [i/(C.P.FM_BASE-1) for i in as_chunks]
    with_alternates = [j for i in as_bits for j in [1-i, i]]

    return with_alternates


def training_sweep():
    # Generates a sine sweep that increases exponentially
    DURATION_SECS = 0.5
    START_HZ = C.P.TOTAL_MINHZ
    END_HZ = C.P.TOTAL_MAXHZ

    length = round(DURATION_SECS * C.HZ)
    t = np.linspace(0, 1, length, dtype=C.TY)

    start_hz = START_HZ * np.pi * 2 * DURATION_SECS
    end_hz = END_HZ * np.pi * 2 * DURATION_SECS

    a = np.log(end_hz) - np.log(start_hz)
    b = start_hz / a

    return np.sin(b * np.exp(a * t) - b)


def training_frequency_bias():
    GOAL_LENGTH = .25
    CYCLE_COUNTS = round(GOAL_LENGTH * C.P.TBC_FREQ)
    LENGTH = round(CYCLE_COUNTS / C.P.TBC_FREQ * C.HZ)
    return Phaser(C.P.TBC_FREQ).emit(LENGTH)


def training_freq_profile():
    SAMPLES = round(C.P.MIN_FREQTIME * C.HZ)
    dft = np.zeros(C.P.dft_size)
    for i in C.P.bin_spacings:
        sgn = C.rng.choice([-1,1])
        dft[i] = sgn * C.P.DFT_BIN_MULT

    audio = U.ttf(dft, SAMPLES) + Phaser(C.P.TBC_FREQ).emit(SAMPLES)
    return audio * C.P.DFT_AMP_MUL


def training_noise():
    SAMPLES = round(C.P.MIN_FREQTIME * C.HZ)
    dft = np.zeros(C.P.dft_size)
    low = U.hz2bin(C.P.TOTAL_MINHZ, SAMPLES, C.HZ)
    hi = U.hz2bin(C.P.TOTAL_MAXHZ, SAMPLES, C.HZ)
    for i in range(low, hi+1):
        dft[i] = C.rng.choice([-1,1])

    audio = U.ttf(dft, SAMPLES) + Phaser(C.P.TBC_FREQ).emit(SAMPLES)
    audio *= .8 / np.max(np.abs(audio))
    return audio


def training_magic():
    SAMPLES = round(C.P.MIN_FREQTIME * C.HZ)
    dft1 = np.zeros(C.P.dft_size)
    dft2 = np.zeros(C.P.dft_size)
    for i in C.P.bin_spacings[::2]:
        sgn = C.rng.choice([-1,1])
        dft1[i] = sgn * C.P.DFT_BIN_MULT

    for i in C.P.bin_spacings[1::2]:
        sgn = C.rng.choice([-1,1])
        dft2[i] = sgn * C.P.DFT_BIN_MULT

    audio1 = U.ttf(dft1, SAMPLES)
    audio2 = U.ttf(dft2, SAMPLES)

    audio = np.append(audio1,audio2)
    audio = np.concat((audio, audio, audio))
    
    audio = audio + Phaser(C.P.TBC_FREQ).emit(len(audio))
    return audio * C.P.DFT_AMP_MUL


def training_intro():
    return np.concat((
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
        training_frequency_bias(),
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
        training_sweep(),
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
        training_noise(),
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
        training_freq_profile(),
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
        training_magic(),
        np.zeros(4*C.P.WIN_SIZE, dtype=C.TY),
    ))


def modulate():
    chunks = read_aud_in_as_chunks()
    chunks = U.ChunkEater(chunks, 0)
    duration = C.P.MIN_FREQTIME * C.HZ
    duration_accumulator = duration

    # yield training_intro()

    tbc = Phaser(C.P.TBC_FREQ)
    clock = False

    while not chunks.is_eof:
        c_amp = 1 if clock else 0
        clock = not clock

        samples = round(duration_accumulator)
        duration_accumulator += duration - samples
        data = [chunks.next() for i in range(len(C.P.bin_spacings)//2*2-2)] + [c_amp, 1-c_amp]
        dft = np.zeros(C.P.dft_size)

        for inx, bit in enumerate(data):
            scale = C.P.DFT_BIN_MULT * C.rng.choice([-1,1])
            dft[C.P.bin_spacings[inx]] = bit * scale

        signal = U.ttf(dft, samples) + tbc.emit(samples)
        yield signal * C.P.DFT_AMP_MUL


def main():
    # Set to 2, 3, 4 for fast decoding, set to -1 for fast iteration
    opt_level = -1
    C.warm_up(opt_level)
    print("The ideal file size multiple for this configuration is %d bytes" % C.B.ideal_file_size_multiple)
    print("Chunk size for this configuration is %s bytes" % (C.B.chunk_size_bits/8.0))

    wr = U.WaveWriter(C.AUD_OUT_PATH, C.AUD_SAMPWIDTH, C.HZ)
    total_time = 0
    before = time.time()
    with wr as file:
        for chunk in modulate():
            total_time += len(chunk) / C.HZ
            file.write(chunk)

    elapsed = time.time()-before
    filesize = os.path.getsize(C.DAT_IN_PATH)
    effective_filesize = ((filesize*8+C.B.chunk_size_bits) // C.B.chunk_size_bits) * C.B.chunk_size_bits / 8
    lin_filesize = os.path.getsize("./linux.dat")
    lin_effective_filesize = ((lin_filesize*8+C.B.chunk_size_bits) // C.B.chunk_size_bits) * C.B.chunk_size_bits / 8
    training_intro_time = len(training_intro()) / C.HZ
    bytes_per_second = effective_filesize/(total_time - training_intro_time)

    print("Generated %.1f seconds of audio in %.1f seconds (%.2f×)" % (total_time, elapsed, total_time/elapsed))
    print("Approx min/MiB: %.1f" % (1024**2/60/bytes_per_second))
    print("Approx baud: %.1f bit/s, approx storage efficiency: %.1fKiB/s" % (bytes_per_second*8, bytes_per_second/1024))
    print("Approx final C-number w/ linux: C-%.0f (mins) \u00b1 wow&flutter & speed misconfiguration & ends" % (lin_effective_filesize/bytes_per_second/60))
    print()
    print("Baud-based measures don't count the length of training intro (%.1fs)" % (training_intro_time))
    print("PRNG state: %s" % (hex(int.from_bytes(C.rng.randbytes(16)))))


if __name__ == "__main__":
    main()

