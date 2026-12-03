import numpy as np

from model.cnn_model import cnn_model


def test_cnn_output_shape_and_parameters():
    model = cnn_model(input_shape=(64, 64, 3), number_of_classes=11)
    output = model(np.zeros((1, 64, 64, 3), dtype=np.float32), training=False)

    assert output.shape == (1, 11)
    assert np.isfinite(output.numpy()).all()
