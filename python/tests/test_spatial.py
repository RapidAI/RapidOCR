import numpy as np
from rapidocr.utils.output import RapidOCROutput
from rapidocr.utils.spatial import ToSpatialMetadata


def test_to_spatial_metadata_reading_order_and_norm():
    # Intentionally unsorted: second line first, right block before left block
    boxes = np.array(
        [
            [[600, 200], [900, 200], [900, 240], [600, 240]],  # line 1, right
            [[100, 205], [400, 205], [400, 245], [100, 245]],  # line 1, left
            [[100, 50], [500, 50], [500, 90], [100, 90]],  # line 0, header
        ],
        dtype=np.float32,
    )
    txts = ("Right", "Left", "Header")
    scores = (0.90, 0.95, 0.99)
    dummy_img = np.zeros((1000, 1000, 3), dtype=np.uint8)

    output = RapidOCROutput(img=dummy_img, boxes=boxes, txts=txts, scores=scores)
    meta = output.to_spatial_metadata(scale=1000)

    assert meta["image_size"] == {"width": 1000, "height": 1000}
    assert meta["telemetry"]["num_lines"] == 2
    assert meta["telemetry"]["num_blocks"] == 3
    assert meta["telemetry"]["min_score"] == 0.9

    ordered_texts = [b["text"] for b in meta["blocks"]]
    assert ordered_texts == ["Header", "Left", "Right"]
    assert meta["blocks"][0]["bbox_norm"] == [100, 50, 500, 90]
    assert meta["blocks"][0]["line_id"] == 0
    assert meta["blocks"][1]["line_id"] == 1
    assert meta["blocks"][2]["line_id"] == 1


def test_to_spatial_metadata_float_scale():
    boxes = np.array([[[250, 500], [750, 500], [750, 750], [250, 750]]])
    meta = ToSpatialMetadata.to(
        boxes=boxes,
        txts=("Amount",),
        scores=(0.88,),
        img_shape=(1000, 1000),
        scale=1,
    )
    assert meta["blocks"][0]["bbox_norm"] == [0.25, 0.5, 0.75, 0.75]


def test_to_spatial_metadata_empty():
    meta = ToSpatialMetadata.to(boxes=np.array([]), txts=(), scores=())
    assert meta["telemetry"]["num_blocks"] == 0
    assert meta["blocks"] == []
