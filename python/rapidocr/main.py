# -*- encoding: utf-8 -*-
# @Author: SWHL
# @Contact: liekkaskono@163.com
import argparse
import copy
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from omegaconf import DictConfig

from .cal_rec_boxes import CalRecBoxes
from .ch_ppocr_cls import TextClassifier, TextClsOutput
from .ch_ppocr_det import TextDetector, TextDetOutput
from .ch_ppocr_rec import TextRecInput, TextRecognizer, TextRecOutput
from .ch_ppocr_rec.main import RTL_LANGS
from .cli import check_install, check_required_files, generate_cfg
from .utils.download_models import download_models
from .utils.load_image import InputType, LoadImage
from .utils.log import logger
from .utils.model_resolver import list_supported_langs, normalize_lang
from .utils.output import RapidOCROutput
from .utils.parse_parameters import ParseParams
from .utils.process_img import (
    apply_vertical_padding,
    get_rotate_crop_image,
    map_boxes_to_original,
    map_img_to_original,
    resize_image_within_bounds,
)
from .utils.typings import LangRec, ModelType, OCRVersion, TaskType
from .utils.utils import filter_by_indices, validate_rtl_dependency
from .utils.vis_res import VisRes

root_dir = Path(__file__).resolve().parent
DEFAULT_CFG_PATH = root_dir / "config.yaml"


@dataclass(frozen=True)
class CallParams:
    """Values for one call. None box_thresh/unclip_ratio uses the detector's."""

    use_det: bool
    use_cls: bool
    use_rec: bool
    return_word_box: bool
    return_single_char_box: bool
    text_score: float
    box_thresh: Optional[float] = None
    unclip_ratio: Optional[float] = None


class RapidOCR:
    def __init__(
        self, config_path: Optional[str] = None, params: Optional[Dict[str, Any]] = None
    ):
        self.cfg = self._load_config(config_path, params)

        logger.setLevel(self.cfg.Global.log_level.upper())

        self._initialize(self.cfg)

    def _load_config(
        self, config_path: Optional[str], params: Optional[Dict[str, Any]]
    ) -> DictConfig:
        if config_path is not None and Path(config_path).exists():
            cfg = ParseParams.load(config_path)
        else:
            cfg = ParseParams.load(DEFAULT_CFG_PATH)

        if params:
            cfg = ParseParams.update_batch(cfg, params)

        if cfg.Global.model_root_dir is None:
            cfg.Global.model_root_dir = root_dir / "models"
        return cfg

    def _initialize(self, cfg: DictConfig):
        self.text_score = cfg.Global.text_score
        self.min_height = cfg.Global.min_height
        self.width_height_ratio = cfg.Global.width_height_ratio

        self.use_det = cfg.Global.use_det
        self.text_det = None
        self._det_model_lock = threading.Lock()

        self.use_cls = cfg.Global.use_cls
        self.text_cls = None
        self._cls_model_lock = threading.Lock()

        self.use_rec = cfg.Global.use_rec
        self.text_rec = None
        self._rec_model_lock = threading.Lock()

        self.load_img = LoadImage()
        self.max_side_len = cfg.Global.max_side_len
        self.min_side_len = cfg.Global.min_side_len

        self.cal_rec_boxes = CalRecBoxes()

        self.return_word_box = cfg.Global.return_word_box
        self.return_single_char_box = cfg.Global.return_single_char_box

        self.cfg = cfg
        self._validate_rec_dependencies()

    def _validate_rec_dependencies(self) -> None:
        if (
            self.use_rec
            and self.text_rec is None
            and normalize_lang(self.cfg.Rec.lang_type) in RTL_LANGS
        ):
            validate_rtl_dependency()

    def __call__(
        self,
        img_content: InputType,
        use_det: Optional[bool] = None,
        use_cls: Optional[bool] = None,
        use_rec: Optional[bool] = None,
        return_word_box: Optional[bool] = None,
        return_single_char_box: Optional[bool] = None,
        text_score: Optional[float] = None,
        box_thresh: Optional[float] = None,
        unclip_ratio: Optional[float] = None,
    ) -> Union[TextDetOutput, TextClsOutput, TextRecOutput, RapidOCROutput]:
        params = self._resolve_params(
            use_det=use_det,
            use_cls=use_cls,
            use_rec=use_rec,
            return_word_box=return_word_box,
            return_single_char_box=return_single_char_box,
            text_score=text_score,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
        )

        ori_img = self.load_img(img_content)
        img, op_record = self.preprocess_img(ori_img)
        det_res, cls_res, rec_res, cropped_img_list = self.run_ocr_steps(
            img, op_record, params
        )
        return self.build_final_output(
            ori_img, det_res, cls_res, rec_res, cropped_img_list, op_record, params
        )

    def _resolve_params(
        self,
        use_det: Optional[bool] = None,
        use_cls: Optional[bool] = None,
        use_rec: Optional[bool] = None,
        return_word_box: Optional[bool] = None,
        return_single_char_box: Optional[bool] = None,
        text_score: Optional[float] = None,
        box_thresh: Optional[float] = None,
        unclip_ratio: Optional[float] = None,
    ) -> CallParams:
        return CallParams(
            use_det=self.use_det if use_det is None else use_det,
            use_cls=self.use_cls if use_cls is None else use_cls,
            use_rec=self.use_rec if use_rec is None else use_rec,
            return_word_box=(
                self.return_word_box if return_word_box is None else return_word_box
            ),
            return_single_char_box=(
                self.return_single_char_box
                if return_single_char_box is None
                else return_single_char_box
            ),
            text_score=self.text_score if text_score is None else text_score,
            box_thresh=box_thresh,
            unclip_ratio=unclip_ratio,
        )

    def _load_det_model(self):
        if self.text_det is None:
            with self._det_model_lock:
                if self.text_det is None:
                    self.cfg.Det.engine_cfg = self.cfg.EngineConfig[
                        self.cfg.Det.engine_type.value
                    ]
                    self.cfg.Det.model_root_dir = self.cfg.Global.model_root_dir
                    self.text_det = TextDetector(self.cfg.Det)
        return self.text_det

    def _load_cls_model(self):
        if self.text_cls is None:
            with self._cls_model_lock:
                if self.text_cls is None:
                    self.cfg.Cls.engine_cfg = self.cfg.EngineConfig[
                        self.cfg.Cls.engine_type.value
                    ]
                    self.cfg.Cls.model_root_dir = self.cfg.Global.model_root_dir
                    self.text_cls = TextClassifier(self.cfg.Cls)
        return self.text_cls

    def _load_rec_model(self):
        if self.text_rec is None:
            with self._rec_model_lock:
                if self.text_rec is None:
                    self.cfg.Rec.engine_cfg = self.cfg.EngineConfig[
                        self.cfg.Rec.engine_type.value
                    ]
                    self.cfg.Rec.font_path = self.cfg.Global.font_path
                    self.cfg.Rec.model_root_dir = self.cfg.Global.model_root_dir
                    self.text_rec = TextRecognizer(self.cfg.Rec)
        return self.text_rec

    def run_ocr_steps(
        self,
        img: np.ndarray,
        op_record: Dict[str, Any],
        params: Optional[CallParams] = None,
    ):
        if params is None:
            params = self._resolve_params()
        det_res, cls_res, rec_res = TextDetOutput(), TextClsOutput(), TextRecOutput()

        if params.use_det:
            try:
                cropped_img_list, det_res = self.detect_and_crop(
                    img, op_record, params.box_thresh, params.unclip_ratio
                )
            except RapidOCRError as e:
                logger.warning(e)
                return TextDetOutput(), TextClsOutput(), TextRecOutput(), []
        else:
            cropped_img_list = [img]

        if params.use_cls:
            try:
                cls_img_list, cls_res = self.cls_and_rotate(cropped_img_list)
            except RapidOCRError as e:
                logger.warning(e)
                return det_res, TextClsOutput(), TextRecOutput(), []
        else:
            cls_img_list = cropped_img_list

        if params.use_rec:
            try:
                rec_res = self.recognize_txt(cls_img_list, params.return_word_box)
            except RapidOCRError as e:
                logger.warning(e)
                return det_res, cls_res, TextRecOutput(), []

        return det_res, cls_res, rec_res, cropped_img_list

    def build_final_output(
        self,
        ori_img: np.ndarray,
        det_res: TextDetOutput,
        cls_res: TextClsOutput,
        rec_res: TextRecOutput,
        cropped_img_list: List[np.ndarray],
        op_record: Dict[str, Any],
        params: Optional[CallParams] = None,
    ) -> Union[TextDetOutput, TextClsOutput, TextRecOutput, RapidOCROutput]:
        if params is None:
            params = self._resolve_params()
        ori_h, ori_w = ori_img.shape[:2]

        if det_res.boxes is not None:
            det_res.boxes = map_boxes_to_original(
                det_res.boxes, op_record, ori_h, ori_w
            )

            ratio_h = op_record["preprocess"]["ratio_h"]
            ratio_w = op_record["preprocess"]["ratio_w"]
            cropped_img_list = map_img_to_original(cropped_img_list, ratio_h, ratio_w)

        rotated_180 = self.get_rotated_180_flags(cls_res)

        # 过滤识别结果为空的值
        if (
            rec_res.txts is not None
            and det_res.boxes is not None
            and det_res.scores is not None
        ):
            valid_ids = [i for i, v in enumerate(rec_res.txts) if v.strip()]

            det_res.boxes = filter_by_indices(det_res.boxes, valid_ids)
            det_res.scores = filter_by_indices(det_res.scores, valid_ids)

            rec_res.imgs = filter_by_indices(rec_res.imgs, valid_ids)
            rec_res.txts = filter_by_indices(rec_res.txts, valid_ids)
            rec_res.word_results = filter_by_indices(rec_res.word_results, valid_ids)
            rec_res.scores = filter_by_indices(rec_res.scores, valid_ids)

            cropped_img_list = filter_by_indices(cropped_img_list, valid_ids)
            if rotated_180 is not None:
                rotated_180 = filter_by_indices(rotated_180, valid_ids)

        # 仅分类结果
        if (
            det_res.boxes is None
            and rec_res.txts is None
            and cls_res.cls_res is not None
        ):
            return cls_res

        # 无有效输出
        if det_res.boxes is None and rec_res.txts is None:
            return RapidOCROutput()

        # 仅识别结果（无检测）
        if det_res.boxes is None and rec_res.txts is not None:
            return rec_res

        # 仅检测结果（无识别）
        if det_res.boxes is not None and rec_res.txts is None:
            return det_res

        if (
            params.return_word_box
            and det_res.boxes is not None
            and all(rec_res.word_results)
        ):
            rec_res.word_results = self.calc_word_boxes(
                cropped_img_list,
                det_res.boxes,
                rec_res,
                rotated_180,
                params.return_single_char_box,
            )

        ocr_res = RapidOCROutput(
            img=ori_img,
            boxes=det_res.boxes,
            txts=rec_res.txts,
            scores=rec_res.scores,
            word_results=rec_res.word_results,
            elapse_list=[det_res.elapse, cls_res.elapse, rec_res.elapse],
            viser=VisRes(
                text_score=params.text_score,
                lang_type=self.cfg.Rec.lang_type,
                font_path=self.cfg.Global.font_path,
            ),
        )

        ocr_res = self.filter_by_text_score(ocr_res, params.text_score)
        return ocr_res if len(ocr_res) > 0 else RapidOCROutput()

    def get_rotated_180_flags(self, cls_res: TextClsOutput) -> Optional[List[bool]]:
        """Which crops the text classifier turned by 180 degrees before recognition."""
        if cls_res.cls_res is None:
            return None

        cls_thresh = self.cfg.Cls.cls_thresh
        return [
            "180" in label and score > cls_thresh for label, score in cls_res.cls_res
        ]

    def calc_word_boxes(
        self,
        img: List[np.ndarray],
        dt_boxes: np.ndarray,
        rec_res: TextRecOutput,
        rotated_180: Optional[List[bool]] = None,
        return_single_char_box: Optional[bool] = None,
    ) -> Any:
        if return_single_char_box is None:
            return_single_char_box = self.return_single_char_box
        rec_res = self.cal_rec_boxes(
            img, dt_boxes, rec_res, return_single_char_box, rotated_180
        )

        origin_words = []
        for word_line in rec_res.word_results:
            origin_words_item = [
                (txt, score, bbox) for txt, score, bbox in word_line if bbox is not None
            ]
            if origin_words_item:
                origin_words.append(tuple(origin_words_item))
        return tuple(origin_words)

    def update_params(self, **kwargs):
        param_map = {
            "use_det": ("use_det",),
            "use_cls": ("use_cls",),
            "use_rec": ("use_rec",),
            "return_word_box": ("return_word_box",),
            "return_single_char_box": ("return_single_char_box",),
            "text_score": ("text_score",),
        }
        det_params = {"box_thresh", "unclip_ratio"}

        for key, value in kwargs.items():
            if value is None:
                continue

            if key in det_params:
                setattr(self.cfg.Det, key, value)

                if self.text_det is not None:
                    setattr(self.text_det.postprocess_op, key, value)
                continue

            path = param_map.get(key)
            if not path:
                raise ValueError(f"Unknown parameter: {key}")

            obj = self
            for attr in path[:-1]:
                obj = getattr(obj, attr)

            setattr(obj, path[-1], value)

        self._validate_rec_dependencies()

    def preprocess_img(self, ori_img: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        if not self.cfg.Global.use_preprocess_img:
            return ori_img, {"preprocess": {"ratio_h": 1.0, "ratio_w": 1.0}}

        img, ratio_h, ratio_w = resize_image_within_bounds(
            ori_img, self.min_side_len, self.max_side_len
        )
        op_record = {"preprocess": {"ratio_h": ratio_h, "ratio_w": ratio_w}}
        return img, op_record

    def detect_and_crop(
        self,
        img: np.ndarray,
        op_record: Dict[str, Any],
        box_thresh: Optional[float] = None,
        unclip_ratio: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], TextDetOutput]:
        det_model = self._load_det_model()

        if self.cfg.Global.use_vertical_padding:
            img, op_record = apply_vertical_padding(
                img, op_record, self.width_height_ratio, self.min_height
            )
        else:
            op_record["padding_1"] = {"top": 0, "left": 0}

        det_kwargs = {
            k: v
            for k, v in (("box_thresh", box_thresh), ("unclip_ratio", unclip_ratio))
            if v is not None
        }
        det_res = det_model(img, **det_kwargs)
        if det_res.boxes is None:
            raise RapidOCRError("The text detection result is empty")

        img_crop_list = self.crop_text_regions(img, det_res.boxes)
        return img_crop_list, det_res

    def crop_text_regions(
        self, img: np.ndarray, det_boxes: np.ndarray
    ) -> List[np.ndarray]:
        img_crop_list = []
        for box in det_boxes:
            img_crop = get_rotate_crop_image(img, copy.deepcopy(box))
            img_crop_list.append(img_crop)
        return img_crop_list

    def cls_and_rotate(
        self, img: List[np.ndarray]
    ) -> Tuple[List[np.ndarray], TextClsOutput]:
        cls_model = self._load_cls_model()

        cls_res = cls_model(img)
        if cls_res.img_list is None:
            raise RapidOCRError("The text classifier is empty")
        return cls_res.img_list, cls_res

    def recognize_txt(
        self, img: List[np.ndarray], return_word_box: Optional[bool] = None
    ) -> TextRecOutput:
        if return_word_box is None:
            return_word_box = self.return_word_box
        rec_model = self._load_rec_model()
        rec_input = TextRecInput(img=img, return_word_box=return_word_box)

        rec_res = rec_model(rec_input)
        if rec_res.txts is None:
            raise RapidOCRError("The text recognize result is empty")

        return rec_res

    def filter_by_text_score(
        self, ocr_res: RapidOCROutput, text_score: Optional[float] = None
    ) -> RapidOCROutput:
        if text_score is None:
            text_score = self.text_score
        filter_boxes, filter_txts, filter_scores, filter_words = [], [], [], []
        for i, (box, txt, score) in enumerate(
            zip(ocr_res.boxes, ocr_res.txts, ocr_res.scores)
        ):
            if score < text_score:
                continue

            if ocr_res.word_results[i]:
                filter_words.append(ocr_res.word_results[i])

            filter_boxes.append(box)
            filter_txts.append(txt)
            filter_scores.append(score)

        ocr_res.boxes = np.array(filter_boxes)
        ocr_res.txts = tuple(filter_txts)
        ocr_res.scores = tuple(filter_scores)
        ocr_res.word_results = tuple(filter_words)
        return ocr_res

    @staticmethod
    def list_supported_langs(task_type, ocr_version, model_type=None):
        if isinstance(task_type, str):
            task_type = TaskType(task_type.lower())

        if isinstance(ocr_version, str):
            ocr_version = OCRVersion(ocr_version)

        if isinstance(model_type, str):
            model_type = ModelType(model_type.lower())

        return list_supported_langs(task_type, ocr_version, model_type)


class RapidOCRError(Exception):
    pass


def has_vis_result(result: RapidOCROutput) -> bool:
    return all(
        getattr(result, attr, None) is not None for attr in ("boxes", "txts", "scores")
    )


def flatten_word_results(word_results):
    if not word_results:
        return []

    flattened = []
    for word_line in word_results:
        if not word_line:
            continue

        if (
            len(word_line) == 3
            and isinstance(word_line[0], str)
            and not isinstance(word_line[2], (list, tuple, np.ndarray))
        ):
            continue

        for word_item in word_line:
            if (
                isinstance(word_item, tuple)
                and len(word_item) == 3
                and word_item[2] is not None
            ):
                flattened.append(word_item)
    return flattened


def parse_args(arg_list: Optional[List[str]] = None):
    parser = argparse.ArgumentParser()
    parser.add_argument("-img", "--img_path", type=str, default=None)
    parser.add_argument("--text_score", type=float, default=0.5)
    parser.add_argument("--lang_type", type=str, default="ch")
    parser.add_argument("--list-langs", action="store_true", dest="list_langs")
    parser.add_argument("--task", choices=[x.value for x in TaskType], default="rec")
    parser.add_argument(
        "--ocr_version", choices=[x.value for x in OCRVersion], default="PP-OCRv5"
    )
    parser.add_argument(
        "--model_type", choices=[x.value for x in ModelType], default="mobile"
    )
    parser.add_argument("-vis", "--vis_res", action="store_true", default=False)
    parser.add_argument("--vis_save_dir", type=Path, default=".")
    parser.add_argument("--font_path", type=str, default=None)
    parser.add_argument(
        "-word", "--return_word_box", action="store_true", default=False
    )

    subparser = parser.add_subparsers(dest="command", help="Sub-command help")
    parser_cfg = subparser.add_parser("config", help="Generate config file")
    parser_cfg.add_argument("--save_cfg_file", type=Path, default=None)
    parser_cfg.set_defaults(func=generate_cfg)

    parser_check = subparser.add_parser(
        "check", help="Check if it is installed correctly "
    )
    parser_check.set_defaults(func=check_install)

    parser_download = subparser.add_parser("download_models", help="Download models")
    parser_download.add_argument("--config", type=str, default=None)
    parser_download.set_defaults(func=download_models)

    args = parser.parse_args(arg_list)
    return args


def normalize_cli_lang_type(lang_type: str) -> Union[LangRec, str]:
    try:
        return LangRec(lang_type)
    except ValueError:
        return lang_type


def main(arg_list: Optional[List[str]] = None):
    args = parse_args(arg_list)

    if args.list_langs:
        print(
            "\n".join(
                RapidOCR.list_supported_langs(
                    args.task, args.ocr_version, args.model_type
                )
            )
        )
        return

    if args.command == "config":
        generate_cfg(args)
        return

    if args.command == "download_models":
        download_models(args.config)
        return

    if args.command == "check":
        check_required_files()

    lang_type = normalize_cli_lang_type(args.lang_type)
    params = {
        "Global.text_score": args.text_score,
        "Global.return_word_box": args.return_word_box,
        "Rec.lang_type": lang_type,
    }
    ocr_engine = RapidOCR(params=params)

    if args.command == "check":
        check_install(ocr_engine, check_files=False)
        return

    if args.img_path is None:
        raise ValueError("Please input the image path")

    if args.return_word_box:
        result = ocr_engine(args.img_path, return_word_box=args.return_word_box)
    else:
        result = ocr_engine(args.img_path)

    print(result)

    if args.vis_res:
        if not has_vis_result(result):
            logger.warning("No OCR result to visualize.")
            return

        vis = VisRes(
            text_score=args.text_score,
            font_path=args.font_path,
            lang_type=lang_type,
        )
        cur_dir = args.vis_save_dir

        if args.return_word_box:
            words_results = flatten_word_results(result.word_results)
            if not words_results:
                logger.warning("No word result to visualize.")
                return

            words, words_scores, words_boxes = list(zip(*words_results))
            vis_img = vis(args.img_path, words_boxes, words, words_scores)
            save_path = cur_dir / f"{Path(args.img_path).stem}_vis_single.png"
            cv2.imwrite(str(save_path), vis_img)
            print(f"The vis single result has saved in {save_path}")
            return

        save_path = cur_dir / f"{Path(args.img_path).stem}_vis.png"
        vis_img = vis(args.img_path, result.boxes, result.txts, result.scores)
        cv2.imwrite(str(save_path), vis_img)
        print(f"The vis result has saved in {save_path}")


if __name__ == "__main__":
    main()
