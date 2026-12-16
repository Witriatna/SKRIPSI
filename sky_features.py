"""Preprocessing sesuai Prediksi_AQI_NEW_1_Sky_Segmentation.ipynb dan konfigurasi Drive."""
import cv2
import numpy as np
from PIL import Image

FEATURE_COLUMNS = [f'{c}_{s}' for c in 'RGBHSV' for s in ('mean','std')] + ['brightness','contrast','contrast_brightness_ratio']
SIZE = (256, 256)


def detect_sky(bgr, detector):
    import torch
    processor, model, sky_id = detector
    rgb_original = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb_original), return_tensors='pt').to(next(model.parameters()).device)
    with torch.inference_mode():
        output = model(**inputs)
        labels = processor.post_process_semantic_segmentation(output, target_sizes=[(SIZE[1], SIZE[0])])[0]
    mask = labels.cpu().numpy() == sky_id
    return float(mask.mean()), mask


def extract_features(bgr, sky_mask):
    rgb = cv2.cvtColor(cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    sky_mask = np.asarray(sky_mask, dtype=bool)
    if sky_mask.shape != rgb.shape[:2] or not sky_mask.any():
        raise ValueError('Mask tidak sejajar atau kosong.')
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
    result = {}
    for name, image, idx, scale in zip('RGBHSV',[rgb]*3+[hsv]*3,[0,1,2]*2,[255,255,255,179,255,255]):
        a = image[:,:,idx][sky_mask].astype(np.float32)/scale
        result.update({name+'_mean':float(a.mean()), name+'_std':float(a.std())})
    b,c = float(gray[sky_mask].mean()),float(gray[sky_mask].std())
    return {**result,'brightness':b,'contrast':c,'contrast_brightness_ratio':c/(b+1e-8)}
