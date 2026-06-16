from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import cv2, numpy as np, pandas as pd, joblib, torch, torchvision.models as tv_models
import torchvision.transforms as transforms
from skimage import feature, measure
from skimage.segmentation import watershed
import base64

app = FastAPI(title="Histopathology ML Engine")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

print("🧠 Loading ML Models...")
final_model = joblib.load('hybrid_model.pkl')
le = joblib.load('label_encoder.pkl')

resnet = tv_models.resnet18(weights=tv_models.ResNet18_Weights.DEFAULT)
feature_extractor = torch.nn.Sequential(*list(resnet.children())[:-1])
feature_extractor.eval()

transform = transforms.Compose([
    transforms.ToPILImage(), transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def extract_features(img_array):
    gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_array, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([120, 40, 20]), np.array([170, 255, 200]))
    k = np.ones((3,3), np.uint8)
    mask_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    dist = cv2.distanceTransform(mask_open, cv2.DIST_L2, 5)
    _, fg = cv2.threshold(dist, 0.5*dist.max(), 255, 0)
    bg = cv2.dilate(mask_open, k, 3)
    unknown = cv2.subtract(bg, np.uint8(fg))
    _, markers = cv2.connectedComponents(np.uint8(fg))
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = watershed(-dist, markers, mask=mask_open)
    props = measure.regionprops(markers, intensity_image=gray)
    feats = [len(props)]
    feats += [np.mean([p.area for p in props]) if props else 0]
    feats += [np.mean([p.eccentricity for p in props]) if props else 0]
    feats += [np.mean([p.solidity for p in props]) if props else 0]
    feats += [np.mean([p.intensity_mean for p in props]) if props else 0]
    try:
        glcm = feature.graycomatrix(gray, distances=[5], angles=[0], levels=256, symmetric=True, normed=True)
        feats += [feature.graycoprops(glcm, 'contrast')[0,0], feature.graycoprops(glcm, 'energy')[0,0]]
    except: feats += [0, 0]
    tensor = transform(cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)).unsqueeze(0)
    with torch.no_grad(): deep = feature_extractor(tensor).numpy().flatten()
    return feats + list(deep), markers

def get_overlay(img, markers):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mask_img = np.zeros_like(rgb)
    for r in measure.regionprops(markers):
        cv2.rectangle(mask_img, (r.bbox[1], r.bbox[0]), (r.bbox[3], r.bbox[2]), (0,255,0), 2)
    out = cv2.addWeighted(rgb, 0.7, mask_img, 0.3, 0)
    _, buf = cv2.imencode('.jpg', cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    return f"data:image/jpeg;base64,{base64.b64encode(buf).decode()}"

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        nparr = np.frombuffer(await file.read(), np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None: raise HTTPException(400, "Invalid image")
        feats, markers = extract_features(img)
        cols = ['nuclei_count','mean_area','mean_eccentricity','mean_solidity','mean_intensity','texture_contrast','texture_energy']
        df = pd.DataFrame([feats], columns=[f"feat_{i}" for i in range(519)])
        for i, c in enumerate(cols): df.rename(columns={f"feat_{i}": c}, inplace=True)
        prob = final_model.predict_proba(df)[0]
        pred = final_model.predict(df)[0]
        conf = prob.max() * 100
        feat_dict = {c: round(feats[i], 2) for i, c in enumerate(cols)}
        return {
            "diagnosis": pred.upper(),
            "confidence": round(conf, 2),
            "features": feat_dict,
            "overlay": get_overlay(img, markers)
        }
    except Exception as e:
        raise HTTPException(500, str(e))