import streamlit as st
import streamlit.components.v1 as components
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
import base64
from PIL import Image
from skimage import exposure
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import warnings
warnings.filterwarnings('ignore')

# Set page config for wide layout
st.set_page_config(page_title="Neural Image Transfer", layout="wide")

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- Cached Model Loading ---
# This prevents Streamlit from reloading ResNet50 every time you click a button
@st.cache_resource
def load_extractor():
    class ResNet50FeatureExtractor(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
            self.stem   = nn.Sequential(backbone.conv1, backbone.bn1,
                                        backbone.relu, backbone.maxpool)
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4
            for p in self.parameters():
                p.requires_grad_(False)
            self.eval()

        def forward(self, x):
            x  = self.stem(x)
            f1 = self.layer1(x)
            f2 = self.layer2(f1)
            f3 = self.layer3(f2)
            f4 = self.layer4(f3)
            return {'layer1': f1, 'layer2': f2, 'layer3': f3, 'layer4': f4}
    
    return ResNet50FeatureExtractor().to(DEVICE)

extractor = load_extractor()

# --- Core Logic Functions (Kept Exactly the Same) ---
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])

def compute_pixel_features(img_rgb):
    img = img_rgb.astype(np.float32)
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]
    brightness = 0.299*R + 0.587*G + 0.114*B
    intensity  = (R + G + B) / 3.0
    gray_norm  = brightness / 255.0
    k = 7
    mean_sq = cv2.blur(gray_norm**2, (k, k))
    sq_mean = cv2.blur(gray_norm,    (k, k))**2
    contrast = np.sqrt(np.maximum(mean_sq - sq_mean, 0))
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    stats = {
        'rgb': {ch: {'mean': float(plane.mean()), 'std': float(plane.std())}
                for ch, plane in zip(['R','G','B'], [R, G, B])},
        'brightness': {'mean': float(brightness.mean()), 'std': float(brightness.std())},
        'contrast':   {'mean': float(contrast.mean()),   'std': float(contrast.std())},
    }
    return dict(R=R, G=G, B=B, brightness=brightness,
                contrast=contrast, intensity=intensity, lab=lab, stats=stats)

def reinhard_color_transfer(src, tgt):
    src_lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    tgt_lab = cv2.cvtColor(tgt, cv2.COLOR_RGB2LAB).astype(np.float32)
    result  = np.zeros_like(tgt_lab)
    for c in range(3):
        mu_s, sig_s = src_lab[:,:,c].mean(), src_lab[:,:,c].std() + 1e-6
        mu_t, sig_t = tgt_lab[:,:,c].mean(), tgt_lab[:,:,c].std() + 1e-6
        result[:,:,c] = (tgt_lab[:,:,c] - mu_t) / sig_t * sig_s + mu_s
    result = np.clip(result, 0, 255).astype(np.uint8)
    return cv2.cvtColor(result, cv2.COLOR_LAB2RGB)

def histogram_match_transfer(src, tgt):
    matched = exposure.match_histograms(tgt, src, channel_axis=2)
    return np.clip(matched, 0, 255).astype(np.uint8)

def blend_transfers(r, h, alpha=0.5):
    return np.clip((1-alpha)*r.astype(np.float32) +
                   alpha*h.astype(np.float32), 0, 255).astype(np.uint8)

def extract_features(img_rgb, size=512):
    pil    = Image.fromarray(img_rgb).resize((size, size), Image.LANCZOS)
    tensor = preprocess(pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        return extractor(tensor)

def compute_structure_weight_map(feats_a, feats_b, target_size):
    layer_weights = {'layer1': 0.05, 'layer2': 0.15,
                     'layer3': 0.35, 'layer4': 0.45}
    H, W     = target_size
    combined = np.zeros((H, W), dtype=np.float32)
    for layer, w in layer_weights.items():
        cos = nn.functional.cosine_similarity(
                  feats_a[layer], feats_b[layer], dim=1, eps=1e-8)
        sim = cos.squeeze().cpu().numpy()
        sim = (sim - sim.min()) / (sim.max() - sim.min() + 1e-8)
        sim = cv2.resize(sim, (W, H), interpolation=cv2.INTER_LINEAR)
        combined += w * sim
    combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)
    return combined

def resnet_guided_spatial_remap(img_a, img_b_norm, feats_a, feats_b, blend_alpha=0.75):
    H, W      = img_a.shape[:2]
    b_resized = cv2.resize(img_b_norm, (W, H), interpolation=cv2.INTER_LANCZOS4)
    wmap      = compute_structure_weight_map(feats_a, feats_b, (H, W))
    wmap3     = np.stack([wmap]*3, axis=2)
    a_f, b_f  = img_a.astype(np.float32), b_resized.astype(np.float32)
    result    = blend_alpha * wmap3 * b_f + (1 - blend_alpha * wmap3) * a_f
    return np.clip(result, 0, 255).astype(np.uint8)

def img_to_b64(arr):
    _, buf = cv2.imencode('.jpg', cv2.cvtColor(arr, cv2.COLOR_RGB2BGR),
                          [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()

def resize_for_memory(img_array, max_dim=800):
    """Resizes large images to prevent Streamlit Free Tier OOM crashes."""
    h, w = img_array.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        return cv2.resize(img_array, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img_array

# --- Streamlit UI ---
st.title("Neural Image Transfer — ResNet50")
st.markdown("""
Upload two images. ResNet50 (pretrained, frozen) extracts deep feature maps from both.
Image B's color distribution is normalized to match Image A, then its pixels are
spatially remapped into Image A's structural layout using Gram matrix similarity.
> **Image A** = source of structure & tone &nbsp;|&nbsp; **Image B** = source of content
""")

col1, col2 = st.columns(2)
with col1:
    img_a_file = st.file_uploader("Image A (structure source — e.g. selfie)", type=["jpg", "jpeg", "png"])
with col2:
    img_b_file = st.file_uploader("Image B (content source — e.g. flamingo scene)", type=["jpg", "jpeg", "png"])

blend_alpha = st.slider("Blend Alpha — 0.1 = strong structure from A, 1.0 = strong content from B", 0.1, 1.0, 0.75, 0.05)

if st.button("Run Transfer", type="primary"):
    if img_a_file and img_b_file:
        with st.spinner("Processing images... This may take a few moments."):
            # Convert uploaded files to numpy arrays
            image_a = np.array(Image.open(img_a_file).convert('RGB'))
            image_b = np.array(Image.open(img_b_file).convert('RGB'))

            # Resize to prevent Streamlit OOM crashes
            image_a = resize_for_memory(image_a)
            image_b = resize_for_memory(image_b)

            H, W     = image_a.shape[:2]
            img_b_r  = cv2.resize(image_b, (W, H), interpolation=cv2.INTER_LANCZOS4)

            img_reinhard = reinhard_color_transfer(image_a, img_b_r)
            img_hist     = histogram_match_transfer(image_a, img_b_r)
            img_blended  = blend_transfers(img_reinhard, img_hist, alpha=0.5)

            feats_a = extract_features(image_a, size=512)
            feats_b = extract_features(image_b, size=512)

            output = resnet_guided_spatial_remap(
                image_a, img_blended, feats_a, feats_b,
                blend_alpha=float(blend_alpha)
            )

            # Metrics
            i1 = image_a.astype(np.float64) / 255.0
            i2 = output.astype(np.float64)  / 255.0
            ssim_val = ssim(i1, i2, channel_axis=2, data_range=1.0)
            psnr_val = psnr(i1, i2, data_range=1.0)
            feats_px = compute_pixel_features(output)
            stats    = feats_px['stats']
            
            st.success("Transfer Complete!")
            
            # Display Results
            res_col1, res_col2, res_col3 = st.columns(3)
            with res_col1:
                st.image(img_reinhard, caption="1. Reinhard color transfer", use_container_width=True)
            with res_col2:
                st.image(img_hist, caption="2. Histogram matched", use_container_width=True)
            with res_col3:
                st.image(output, caption="3. Final output (ResNet50 guided)", use_container_width=True)

            # Display Metrics
            st.info(
                f"**SSIM:** {ssim_val:.4f} | **PSNR:** {psnr_val:.2f} dB  \n"
                f"**Output RGB mean:** R {stats['rgb']['R']['mean']:.1f}, "
                f"G {stats['rgb']['G']['mean']:.1f}, "
                f"B {stats['rgb']['B']['mean']:.1f}  \n"
                f"**Brightness mean:** {stats['brightness']['mean']:.1f} | "
                f"**Contrast mean:** {stats['contrast']['mean']:.4f}"
            )

            # Prepare Animation Data
            wmap_vis   = (compute_structure_weight_map(feats_a, feats_b, (H, W)) * 255).astype(np.uint8)
            wmap_color = cv2.applyColorMap(cv2.cvtColor(wmap_vis, cv2.COLOR_GRAY2BGR), cv2.COLORMAP_HOT)
            wmap_rgb   = cv2.cvtColor(wmap_color, cv2.COLOR_BGR2RGB)

            anim_data = "|".join([
                img_to_b64(image_a),
                img_to_b64(img_b_r),
                img_to_b64(img_blended),
                img_to_b64(wmap_rgb),
                img_to_b64(output)
            ])

            st.markdown("---")
            st.markdown("### Pipeline animation")
            
            # Injecting the JS animation with the real data directly interpolated
            html_code = f"""
            <div id="anim-root" style="font-family:sans-serif">
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px;flex-wrap:wrap">
              <button onclick="startAnim()" id="runBtn" style="padding:6px 18px;font-size:13px;border-radius:6px;border:1px solid #1d4ed8;background:#2563eb;color:#fff;cursor:pointer">Run animation</button>
              <button onclick="resetAnim()" style="padding:6px 14px;font-size:13px;border-radius:6px;border:1px solid #ccc;background:#fff;cursor:pointer">Reset</button>
              <div style="display:flex;align-items:center;gap:6px;font-size:13px;color:#555">
                <span>Speed</span>
                <input type="range" id="spd" min="1" max="5" value="3" step="1" style="width:80px" oninput="document.getElementById('spdLbl').textContent=this.value+'x'">
                <span id="spdLbl">3x</span>
              </div>
            </div>
            <div style="height:3px;background:#e5e7eb;border-radius:2px;margin-bottom:10px">
              <div id="prog" style="height:100%;background:#2563eb;width:0%;border-radius:2px;transition:width 0.05s"></div>
            </div>
            <div style="display:flex;gap:8px;margin-bottom:12px;flex-wrap:wrap">
              <div style="flex:1;min-width:70px;background:#f9f9f9;border-radius:6px;padding:7px 10px"><div style="font-size:10px;color:#888">Stage</div><div id="stageNum" style="font-size:15px;font-weight:500">-</div></div>
              <div style="flex:1;min-width:70px;background:#f9f9f9;border-radius:6px;padding:7px 10px"><div style="font-size:10px;color:#888">Pixels</div><div id="pixCount" style="font-size:15px;font-weight:500">0</div></div>
              <div style="flex:1;min-width:70px;background:#f9f9f9;border-radius:6px;padding:7px 10px"><div style="font-size:10px;color:#888">SSIM</div><div id="ssimVal" style="font-size:15px;font-weight:500">-</div></div>
              <div style="flex:1;min-width:70px;background:#f9f9f9;border-radius:6px;padding:7px 10px"><div style="font-size:10px;color:#888">Color dist</div><div id="colorDist" style="font-size:15px;font-weight:500">-</div></div>
            </div>
            <div style="display:flex;align-items:flex-start;gap:4px;flex-wrap:wrap;justify-content:center;margin-bottom:12px">
              <div style="display:flex;flex-direction:column;align-items:center">
                <div style="font-size:11px;font-weight:500;color:#555;padding:4px 0 2px">Image A</div>
                <div style="width:110px;height:110px;border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#f5f5f5;position:relative">
                  <canvas id="c0" width="110" height="110" style="width:100%;height:100%;display:block"></canvas>
                  <span style="position:absolute;top:4px;left:4px;font-size:9px;font-weight:600;padding:1px 5px;border-radius:3px;background:#fff;border:1px solid #ddd;color:#666">source</span>
                </div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:36px;width:32px">
                <svg width="24" height="16" viewBox="0 0 24 16"><line x1="0" y1="8" x2="18" y2="8" stroke="#ccc" stroke-width="1.5"/><polyline points="13,3 19,8 13,13" fill="none" stroke="#ccc" stroke-width="1.5" stroke-linejoin="round"/></svg>
                <div style="font-size:9px;color:#aaa;text-align:center;line-height:1.3;margin-top:3px">pixel<br>analysis</div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center">
                <div style="font-size:11px;font-weight:500;color:#555;padding:4px 0 2px">Image B</div>
                <div style="width:110px;height:110px;border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#f5f5f5;position:relative">
                  <canvas id="c1" width="110" height="110" style="width:100%;height:100%;display:block"></canvas>
                  <span style="position:absolute;top:4px;left:4px;font-size:9px;font-weight:600;padding:1px 5px;border-radius:3px;background:#fff;border:1px solid #ddd;color:#666">content</span>
                </div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:36px;width:32px">
                <svg width="24" height="16" viewBox="0 0 24 16"><line x1="0" y1="8" x2="18" y2="8" stroke="#ccc" stroke-width="1.5"/><polyline points="13,3 19,8 13,13" fill="none" stroke="#ccc" stroke-width="1.5" stroke-linejoin="round"/></svg>
                <div style="font-size:9px;color:#aaa;text-align:center;line-height:1.3;margin-top:3px">color<br>transfer</div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center">
                <div style="font-size:11px;font-weight:500;color:#555;padding:4px 0 2px">Normalized B</div>
                <div style="width:110px;height:110px;border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#f5f5f5;position:relative">
                  <canvas id="c2" width="110" height="110" style="width:100%;height:100%;display:block"></canvas>
                  <canvas id="cScan" width="110" height="110" style="position:absolute;top:0;left:0;width:100%;height:100%;pointer-events:none"></canvas>
                  <span style="position:absolute;top:4px;left:4px;font-size:9px;font-weight:600;padding:1px 5px;border-radius:3px;background:#fff;border:1px solid #ddd;color:#666">reinhard</span>
                </div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:36px;width:32px">
                <svg width="24" height="16" viewBox="0 0 24 16"><line x1="0" y1="8" x2="18" y2="8" stroke="#ccc" stroke-width="1.5"/><polyline points="13,3 19,8 13,13" fill="none" stroke="#ccc" stroke-width="1.5" stroke-linejoin="round"/></svg>
                <div style="font-size:9px;color:#aaa;text-align:center;line-height:1.3;margin-top:3px">ResNet50<br>map</div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center">
                <div style="font-size:11px;font-weight:500;color:#555;padding:4px 0 2px">Weight map</div>
                <div style="width:110px;height:110px;border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#f5f5f5;position:relative">
                  <canvas id="c3" width="110" height="110" style="width:100%;height:100%;display:block"></canvas>
                  <span style="position:absolute;top:4px;left:4px;font-size:9px;font-weight:600;padding:1px 5px;border-radius:3px;background:#fff;border:1px solid #ddd;color:#666">structural</span>
                </div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;padding-top:36px;width:32px">
                <svg width="24" height="16" viewBox="0 0 24 16"><line x1="0" y1="8" x2="18" y2="8" stroke="#ccc" stroke-width="1.5"/><polyline points="13,3 19,8 13,13" fill="none" stroke="#ccc" stroke-width="1.5" stroke-linejoin="round"/></svg>
                <div style="font-size:9px;color:#aaa;text-align:center;line-height:1.3;margin-top:3px">spatial<br>remap</div>
              </div>
              <div style="display:flex;flex-direction:column;align-items:center">
                <div style="font-size:11px;font-weight:500;color:#555;padding:4px 0 2px">Output</div>
                <div style="width:110px;height:110px;border:1px solid #e0e0e0;border-radius:8px;overflow:hidden;background:#f5f5f5;position:relative">
                  <canvas id="c4" width="110" height="110" style="width:100%;height:100%;display:block"></canvas>
                  <span style="position:absolute;top:4px;left:4px;font-size:9px;font-weight:600;padding:1px 5px;border-radius:3px;background:#fff;border:1px solid #ddd;color:#666">final</span>
                </div>
              </div>
            </div>
            <div id="logLine" style="font-size:11px;color:#666;font-family:monospace;min-height:16px">Images ready. Press Run animation.</div>
            </div>
            <script>
            (function(){
              const W=110,H=110;
              const ctxs=[0,1,2,3,4].map(i=>document.getElementById('c'+i).getContext('2d'));
              const scanCtx=document.getElementById('cScan').getContext('2d');
              let raf=null,running=false,imgs=null;
              function clr(ctx){ctx.clearRect(0,0,W,H);ctx.fillStyle='#f5f5f5';ctx.fillRect(0,0,W,H);}
              [0,1,2,3,4].forEach(i=>clr(ctxs[i]));
              
              function loadB64(b64,cb){
                const img=new Image();
                img.onload=function(){
                  const c=document.createElement('canvas');c.width=W;c.height=H;
                  c.getContext('2d').drawImage(img,0,0,W,H);
                  cb(c.getContext('2d').getImageData(0,0,W,H));
                };
                img.src='data:image/jpeg;base64,'+b64;
              }
              
              const pyData = "{anim_data}"; // Streamlit injects the python variable here
              const parts = pyData.split('|');
              let loaded=0;
              const newImgs=new Array(5);
              parts.forEach((b64,i)=>loadB64(b64,function(d){
                newImgs[i]=d;loaded++;
                if(loaded===5){
                  imgs=newImgs;
                  ctxs[0].putImageData(imgs[0],0,0);ctxs[1].putImageData(imgs[1],0,0);
                }
              }));
              
              function cSSIM(a,b){let mu1=0,mu2=0,n=W*H;for(let i=0;i<a.data.length;i+=4){mu1+=a.data[i]+a.data[i+1]+a.data[i+2];mu2+=b.data[i]+b.data[i+1]+b.data[i+2];}mu1/=(n*3);mu2/=(n*3);let s1=0,s2=0,s12=0;for(let i=0;i<a.data.length;i+=4)for(let c=0;c<3;c++){s1+=(a.data[i+c]-mu1)**2;s2+=(b.data[i+c]-mu2)**2;s12+=(a.data[i+c]-mu1)*(b.data[i+c]-mu2);}s1=Math.sqrt(s1/(n*3));s2=Math.sqrt(s2/(n*3));s12/=(n*3);return((2*mu1*mu2+6.5025)*(2*s12+58.5225))/((mu1**2+mu2**2+6.5025)*(s1**2+s2**2+58.5225));}
              function cDist(a,b){let d=0,n=W*H;for(let i=0;i<a.data.length;i+=4)d+=Math.sqrt((a.data[i]-b.data[i])**2+(a.data[i+1]-b.data[i+1])**2+(a.data[i+2]-b.data[i+2])**2);return(d/n).toFixed(1);}
              const STAGES=['1 / 4','2 / 4','3 / 4','4 / 4'];
              const MSGS=['Pixel analysis — reading R, G, B per pixel...','Color normalization — Reinhard Lab-space transfer...','ResNet50 — building structural weight map...','Spatial remapping — placing B pixels into A layout...'];
              
              window.startAnim=function(){
                if(running||!imgs)return;
                running=true;document.getElementById('runBtn').disabled=true;
                clr(ctxs[2]);clr(ctxs[3]);clr(ctxs[4]);scanCtx.clearRect(0,0,W,H);
                document.getElementById('prog').style.width='0%';
                let stage=0,row=0;
                function tick(){
                  if(!running)return;
                  const spd=parseInt(document.getElementById('spd').value),rpf=Math.max(1,spd*2);
                  document.getElementById('stageNum').textContent=STAGES[stage]||'done';
                  document.getElementById('logLine').textContent=MSGS[stage]||'';
                  if(stage===0){
                    row+=rpf;scanCtx.clearRect(0,0,W,H);
                    if(row<H){scanCtx.fillStyle='rgba(37,99,235,0.3)';scanCtx.fillRect(0,row,W,rpf);}
                    document.getElementById('prog').style.width=Math.min(row/H*25,25).toFixed(1)+'%';
                    document.getElementById('pixCount').textContent=Math.min(row,H)*W;
                    if(row>=H){stage=1;row=0;scanCtx.clearRect(0,0,W,H);}
                  }else if(stage===1){
                    for(let r=0;r<rpf&&row<H;r++,row++)ctxs[2].putImageData(imgs[2],0,0,0,0,W,row+1);
                    scanCtx.clearRect(0,0,W,H);
                    if(row<H){scanCtx.fillStyle='rgba(37,99,235,0.5)';scanCtx.fillRect(0,row,W,2);}
                    document.getElementById('prog').style.width=(25+Math.min(row/H*25,25)).toFixed(1)+'%';
                    document.getElementById('pixCount').textContent=Math.min(row,H)*W;
                    if(row>=H){stage=2;row=0;scanCtx.clearRect(0,0,W,H);}
                  }else if(stage===2){
                    for(let r=0;r<rpf&&row<H;r++,row++)ctxs[3].putImageData(imgs[3],0,0,0,0,W,row+1);
                    document.getElementById('prog').style.width=(50+Math.min(row/H*25,25)).toFixed(1)+'%';
                    document.getElementById('pixCount').textContent=Math.min(row,H)*W;
                    if(row>=H){stage=3;row=0;}
                  }else if(stage===3){
                    const cpf=Math.max(1,spd*3);
                    for(let c=0;c<cpf&&row<W;c++,row++)ctxs[4].putImageData(imgs[4],0,0,0,0,row+1,H);
                    document.getElementById('prog').style.width=(75+Math.min(row/W*25,25)).toFixed(1)+'%';
                    document.getElementById('pixCount').textContent=Math.min(row,W)*H;
                    if(row>W/2){document.getElementById('ssimVal').textContent=cSSIM(imgs[0],imgs[4]).toFixed(3);document.getElementById('colorDist').textContent=cDist(imgs[1],imgs[4]);}
                    if(row>=W){
                      document.getElementById('prog').style.width='100%';
                      document.getElementById('logLine').textContent='Transfer complete — B content remapped into A structure and tone.';
                      document.getElementById('stageNum').textContent='done';
                      document.getElementById('pixCount').textContent=(W*H).toLocaleString();
                      running=false;document.getElementById('runBtn').disabled=false;return;
                    }
                  }
                  raf=requestAnimationFrame(tick);
                }
                raf=requestAnimationFrame(tick);
              };
              
              window.resetAnim=function(){
                if(raf)cancelAnimationFrame(raf);running=false;
                document.getElementById('runBtn').disabled=false;
                if(imgs){ctxs[0].putImageData(imgs[0],0,0);ctxs[1].putImageData(imgs[1],0,0);}else{clr(ctxs[0]);clr(ctxs[1]);}
                clr(ctxs[2]);clr(ctxs[3]);clr(ctxs[4]);scanCtx.clearRect(0,0,W,H);
                document.getElementById('prog').style.width='0%';
                document.getElementById('logLine').textContent='Images ready. Press Run animation.';
                document.getElementById('stageNum').textContent='-';document.getElementById('pixCount').textContent='0';
                document.getElementById('ssimVal').textContent='-';document.getElementById('colorDist').textContent='-';
              };
            })();
            </script>
            """
            
            components.html(html_code, height=350)
    else:
        st.warning("Please upload both images first.")

st.markdown("""
---
### How it works
1. **Pixel analysis** — R, G, B values, brightness (`0.299R + 0.587G + 0.114B`), local contrast, intensity extracted per pixel
2. **Color normalization** — Reinhard Lab-space z-score transfer + histogram matching (blended 50/50)
3. **ResNet50 feature extraction** — 4 layer feature maps (256→512→1024→2048 channels) from frozen pretrained weights
4. **Spatial remapping** — Gram matrix cosine similarity builds a weight map; B pixels placed in A's structural layout
5. **Evaluation** — SSIM, PSNR, per-channel RGB statistics
""")