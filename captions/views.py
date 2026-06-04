from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
from django.conf import settings
import os
import torch
import torch.nn as nn
from collections import defaultdict

from .models import VideoCaption

# ── Device ──
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[MODEL] Using device: {DEVICE}")

# ── Paths ──
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CLIPS_DIR = os.path.join(BASE_DIR, "YouTubeClips")
CAPTIONS_FILE = os.path.join(BASE_DIR, "AllVideoDescriptions.txt")

MAX_LEN = 15
FEATURE_DIM = 1280
MAX_VIDEOS = 200
CAPTIONS_PER_VIDEO = 5

# ── Global cache ──
_model = None
_word2idx = None
_idx2word = None
_cnn = None
_feature_cache = {}

_last_pil_frames = []

# ── BLIP globals ──
_blip_model = None
_blip_processor = None


def _load_blip():
    global _blip_model, _blip_processor
    if _blip_model is not None:
        return _blip_processor, _blip_model

    from transformers import BlipProcessor, BlipForConditionalGeneration
    print("[BLIP] Loading Salesforce/blip-image-captioning-large ...")
    _blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-large")
    _blip_model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-large",
        torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32,
    ).to(DEVICE)
    _blip_model.eval()
    print("[BLIP] ✅ Ready")
    return _blip_processor, _blip_model


def load_msvd_captions(captions_file, clips_dir, max_videos=MAX_VIDEOS, captions_per_video=CAPTIONS_PER_VIDEO):
    video_captions = defaultdict(list)
    with open(captions_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(" ", 1)
            if len(parts) < 2:
                continue
            video_id = parts[0]
            caption = parts[1].strip().lower()
            video_path = os.path.join(clips_dir, f"{video_id}.avi")
            if os.path.exists(video_path):
                if len(video_captions[video_id]) < captions_per_video:
                    video_captions[video_id].append(caption)
    video_ids = list(video_captions.keys())[:max_videos]
    return {vid: video_captions[vid] for vid in video_ids}


def build_tokenizer(all_captions):
    word2idx = {"<pad>": 0, "<unk>": 1, "startseq": 2, "endseq": 3}
    idx2word = {0: "<pad>", 1: "<unk>", 2: "startseq", 3: "endseq"}
    for cap in all_captions:
        for word in cap.split():
            if word not in word2idx:
                idx2word[len(word2idx)] = word
                word2idx[word] = len(word2idx)
    return word2idx, idx2word


def encode_caption(caption, word2idx, max_len):
    tokens = ["startseq"] + caption.split() + ["endseq"]
    seq = [word2idx.get(w, 1) for w in tokens]
    if len(seq) < max_len:
        seq += [0] * (max_len - len(seq))
    return seq[:max_len]


def get_cnn():
    global _cnn
    if _cnn is not None:
        return _cnn
    import torchvision.models as models
    cnn = models.mobilenet_v2(weights="IMAGENET1K_V1")
    cnn.classifier = nn.Identity()
    cnn = cnn.to(DEVICE)
    cnn.eval()
    _cnn = cnn
    print("[CNN] MobileNetV2 loaded")
    return _cnn


def extract_features_from_video(video_path):
    global _last_pil_frames

    if video_path in _feature_cache:
        _last_pil_frames = _feature_cache.get(video_path + "_frames", [])
        return _feature_cache[video_path]

    import cv2
    import torchvision.transforms as transforms
    from PIL import Image

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    pil_frames = []
    tensor_frames = []
    count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % 10 == 0:
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(frame_rgb)
                pil_frames.append(pil_img)
                tensor_frames.append(transform(pil_img))
            except:
                pass
        if len(tensor_frames) == 10:
            break
        count += 1
    cap.release()

    if not tensor_frames:
        return None

    cnn = get_cnn()
    with torch.no_grad():
        batch = torch.stack(tensor_frames).to(DEVICE)
        features = cnn(batch)
        video_feature = features.mean(dim=0)

    _feature_cache[video_path] = video_feature
    _feature_cache[video_path + "_frames"] = pil_frames
    _last_pil_frames = pil_frames

    return video_feature


class VideoCaptionModel(nn.Module):
    def __init__(self, vocab_size, feature_dim=FEATURE_DIM, embed_dim=512, hidden_dim=512):
        super().__init__()
        self.feature_proj = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=2,
                            batch_first=True, dropout=0.3)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, video_feat, caption_seq):
        proj = self.feature_proj(video_feat)
        h0 = proj.unsqueeze(0).repeat(2, 1, 1)
        c0 = torch.zeros_like(h0)
        embed = self.embedding(caption_seq)
        lstm_out, _ = self.lstm(embed, (h0, c0))
        out = self.fc(lstm_out)
        return out


def get_model_and_tokenizer():
    global _model, _word2idx, _idx2word

    if _model is not None:
        return _model, _word2idx, _idx2word

    print("[MODEL] Loading MSVD captions...")
    video_captions = load_msvd_captions(CAPTIONS_FILE, CLIPS_DIR)
    print(f"[MODEL] Loaded {len(video_captions)} videos with captions")

    all_captions = []
    for caps in video_captions.values():
        all_captions.extend(caps)

    word2idx, idx2word = build_tokenizer(all_captions)
    vocab_size = len(word2idx)
    print(f"[MODEL] Vocab size: {vocab_size} | Device: {DEVICE}")

    print("[MODEL] Extracting CNN features from training videos...")
    get_cnn()

    video_features = {}
    for i, (video_id, caps) in enumerate(video_captions.items()):
        video_path = os.path.join(CLIPS_DIR, f"{video_id}.avi")
        feat = extract_features_from_video(video_path)
        if feat is not None:
            video_features[video_id] = feat
        if (i + 1) % 20 == 0:
            print(f"[CNN] Processed {i+1}/{len(video_captions)} videos...")

    print(f"[MODEL] Features extracted for {len(video_features)} videos")

    X_feats, X_seqs, Y_targets = [], [], []
    for video_id, caps in video_captions.items():
        if video_id not in video_features:
            continue
        feat = video_features[video_id]
        for cap in caps:
            seq = encode_caption(cap, word2idx, MAX_LEN)
            for i in range(1, MAX_LEN):
                if seq[i] == 0:
                    break
                X_feats.append(feat.cpu())
                X_seqs.append(seq[:])
                Y_targets.append(seq[i])

    X_feats = torch.stack(X_feats).to(DEVICE)
    X_seqs = torch.tensor(X_seqs, dtype=torch.long).to(DEVICE)
    Y_targets = torch.tensor(Y_targets, dtype=torch.long).to(DEVICE)
    print(f"[MODEL] Training samples: {len(X_feats)}")

    model = VideoCaptionModel(vocab_size=vocab_size).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    EPOCHS = 30
    BATCH_SIZE = 256
    model.train()
    n = len(X_feats)

    for epoch in range(EPOCHS):
        perm = torch.randperm(n)
        X_feats = X_feats[perm]
        X_seqs = X_seqs[perm]
        Y_targets = Y_targets[perm]
        total_loss = 0
        batches = 0
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            xf = X_feats[start:end]
            xs = X_seqs[start:end]
            yt = Y_targets[start:end]
            optimizer.zero_grad()
            out = model(xf, xs)
            out_last = out[:, -1, :]
            loss = criterion(out_last, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        scheduler.step()
        avg_loss = total_loss / batches
        if (epoch + 1) % 5 == 0:
            print(f"[MODEL] Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f}")

    model.eval()
    _model = model
    _word2idx = word2idx
    _idx2word = idx2word
    print("[MODEL] ✅ Training complete")
    return _model, _word2idx, _idx2word


def generate_caption(video_feature, model, word2idx, idx2word):
    # ── Step 1: Run LSTM ──
    model.eval()
    tokens = ["startseq"]
    used = set()
    with torch.no_grad():
        for _ in range(MAX_LEN):
            seq = encode_caption(" ".join(tokens), word2idx, MAX_LEN)
            seq_t = torch.tensor([seq], dtype=torch.long).to(DEVICE)
            feat_t = video_feature.unsqueeze(0).to(DEVICE)
            out = model(feat_t, seq_t)
            pos = min(len(tokens) - 1, MAX_LEN - 1)
            pred = out[0, pos]
            idx = pred.argmax().item()
            word = idx2word.get(idx)
            if not word or word in ("<pad>", "<unk>") or word in used:
                break
            used.add(word)
            tokens.append(word)
            if word == "endseq":
                break

    lstm_caption = " ".join(w for w in tokens if w not in ("startseq", "endseq")).strip()

    # ── Step 2: Run BLIP ──
    frames = _last_pil_frames
    if not frames:
        print("\n" + "="*55)
        print("       CAPTION COMPARISON")
        print("="*55)
        print(f"  [LSTM]  →  {lstm_caption or '(empty)'}")
        print(f"  [BLIP]  →  (no frames available, using LSTM fallback)")
        print("="*55 + "\n")
        return lstm_caption or "a person is performing an activity"

    processor, blip_model = _load_blip()
    captions = []
    for frame in frames:
        inputs = processor(images=frame, return_tensors="pt").to(
            DEVICE, torch.float16 if DEVICE.type == "cuda" else torch.float32
        )
        with torch.no_grad():
            out = blip_model.generate(
                **inputs,
                max_new_tokens=30,
                num_beams=5,
                length_penalty=1.0,
            )
        cap = processor.decode(out[0], skip_special_tokens=True).strip().lower()
        if cap:
            captions.append(cap)

    if not captions:
        print("\n" + "="*55)
        print("       CAPTION COMPARISON")
        print("="*55)
        print(f"  [LSTM]  →  {lstm_caption or '(empty)'}")
        print(f"  [BLIP]  →  (no output, using LSTM fallback)")
        print("="*55 + "\n")
        return lstm_caption or "a person is performing an activity"

    blip_caption = max(captions, key=lambda c: len(c.split()))

    # ── Print comparison ──
    print("\n" + "="*55)
    print("       CAPTION COMPARISON")
    print("="*55)
    print(f"  [LSTM]  →  {lstm_caption or '(empty)'}")
    print(f"  [BLIP]  →  {blip_caption}")
    print("="*55 + "\n")

    return blip_caption


# ── VIEWS ──
def index(request):
    recent = VideoCaption.objects.order_by("-created_at")[:5]
    return render(request, "index.html", {"recent": recent})

def analytics(request):
    total = VideoCaption.objects.count()
    unique_videos = VideoCaption.objects.values("video_name").distinct().count()
    recent_all = VideoCaption.objects.order_by("-created_at")[:10]
    return render(request, "analytics.html", {
        "total": total,
        "unique_videos": unique_videos,
        "recent_all": recent_all,
    })

@csrf_exempt
def generate(request):
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)

    video_file = request.FILES.get("video")
    if not video_file:
        return JsonResponse({"error": "No video file uploaded"}, status=400)

    ext = os.path.splitext(video_file.name)[1].lower()
    if ext not in [".mp4", ".avi", ".mov", ".mkv"]:
        return JsonResponse({"error": "Unsupported format. Use mp4, avi, mov or mkv"}, status=400)

    path = default_storage.save(f"videos/{video_file.name}", ContentFile(video_file.read()))
    full_path = os.path.join(settings.MEDIA_ROOT, path)

    try:
        model, word2idx, idx2word = get_model_and_tokenizer()
        video_feature = extract_features_from_video(full_path)

        if video_feature is None:
            return JsonResponse({"error": "Could not extract frames from video"}, status=400)

        caption = generate_caption(video_feature, model, word2idx, idx2word)

        record = VideoCaption.objects.create(
            video_name=video_file.name,
            caption=caption,
        )

        return JsonResponse({
            "caption": caption,
            "video_name": video_file.name,
            "id": record.id,
            "device": str(DEVICE),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return JsonResponse({"error": str(e)}, status=500)

    finally:
        if os.path.exists(full_path):
            os.remove(full_path)