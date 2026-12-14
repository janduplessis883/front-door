import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from front_door.transcribe import prepare_audio


class PrepareAudioTest(unittest.TestCase):
    def test_trims_resamples_and_normalises_stereo_audio(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "stereo.wav"
            prepared = Path(directory) / "mono.wav"
            tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(32000) / 32000)
            signal = np.pad(tone, 32000) + 0.1
            sf.write(source, np.column_stack((signal, signal)), 32000)

            prepare_audio(source, prepared)

            samples, rate = sf.read(prepared)
            self.assertEqual((rate, samples.ndim, sf.info(prepared).subtype), (16000, 1, "PCM_16"))
            self.assertLess(len(samples), 32000)
            self.assertAlmostEqual(np.max(np.abs(samples)), 0.95, places=4)
