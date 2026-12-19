import unittest
import numpy as np
from poker_ai_pro.h5_831 import counter_reading, COUNTER_ICON


class Counter60(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((984, 556, 3), dtype=np.uint8)
        self.frame[72:88, 74:89] = (107, 56, 232)
        self.frame[80:87, 66:74] = (130, 150, 208)
        self.frame[94:99, 60:75] = (130, 150, 208)

    def test_compressed_ink(self):
        # Measured green intensities, not thresholded white cores.
        for digit, pixels in (
            (5, '3739425555533f373565aca79a493a3586a2635a3a373494b6a38d4136335f6972aa613a39694f478c723a368a9784a84f37374b707e6c3b37353838383b39'),
            (7, '38415157595b3e384b8d969eb75b393d4a4b6ca64d3c3c37407f8b3a383a37579d673738383c8195433b39374f9d67373536364e6b4836373635353737363a'),
            (8, '3938445355493934348da8a599423638b18776a84d393598b3a9ac423a38aa9687aa473a49bf604b995b3b3da79782a44b393756757d6239383539383b3836'),
        ):
            self.frame[75:84,78:85,1] = np.frombuffer(bytes.fromhex(pixels), np.uint8).reshape(9,7)
            self.assertEqual(counter_reading(self.frame), (digit, COUNTER_ICON, 'squid_icon_contrast_digit'))
            hidden = self.frame.copy()
            hidden[80:87, 66:74] = 0
            hidden[94:99] = 0
            self.assertIsNone(counter_reading(hidden)[0])

    def test_missing_or_covered(self):
        self.assertIsNone(counter_reading(self.frame)[0])
        self.frame[75:84,78:85] = 255
        self.assertIsNone(counter_reading(self.frame)[0])
        self.frame[:] = (64, 88, 0)
        self.assertIsNone(counter_reading(self.frame)[0])
