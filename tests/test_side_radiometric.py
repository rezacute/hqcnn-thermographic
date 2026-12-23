import glob
import os

import numpy as np
import pytest
from PIL import Image

from side.radiometric import decode_flir_jpeg
from side_helpers import drop_last_flir_segment, fake_torso, write_flir_jpeg

REAL = os.path.isdir('dataset/breast-thermography/Benign')


def test_round_trip(tmp_path):
    t = fake_torso(seed=1); p = str(tmp_path / 'IIR0001_anterior.jpg'); write_flir_jpeg(p, t)
    assert np.abs(decode_flir_jpeg(p) - t).max() < 0.05


def test_plain_or_truncated_jpeg_names_the_file(tmp_path):
    plain = str(tmp_path / 'IIR0002_anterior.jpg'); Image.new('L', (320, 240)).save(plain)
    with pytest.raises(ValueError, match='IIR0002_anterior.jpg'): decode_flir_jpeg(plain)
    cut = str(tmp_path / 'IIR0003_anterior.jpg'); write_flir_jpeg(cut, fake_torso()); drop_last_flir_segment(cut)
    with pytest.raises(ValueError, match='IIR0003_anterior.jpg'): decode_flir_jpeg(cut)


def test_bad_camera_values_name_the_file(tmp_path):
    zero = str(tmp_path / 'IIR0004_anterior.jpg'); write_flir_jpeg(zero, fake_torso(), camera_info=bytes(0x320))
    with pytest.raises(ValueError, match='IIR0004_anterior.jpg'): decode_flir_jpeg(zero)
    hot = str(tmp_path / 'IIR0005_anterior.jpg'); write_flir_jpeg(hot, fake_torso(), emissivity=1.5)
    with pytest.raises(ValueError, match='IIR0005_anterior.jpg.*emissivity'): decode_flir_jpeg(hot)


@pytest.mark.skipif(not REAL, reason='dataset absent')
def test_every_real_picture_decodes():
    files = glob.glob('dataset/breast-thermography/*/IIR*/*_anterior.jpg'); assert len(files) == 119
    med = [np.median(decode_flir_jpeg(f)) for f in files]
    assert 27 < min(med) and max(med) < 36
