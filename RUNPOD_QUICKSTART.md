# RunPod H200 Quick Start Guide

Complete guide to fine-tune nanoVLM for llama.cpp on a fresh RunPod H200 instance.

**Total time: ~3-4 hours**

---

## Prerequisites

Before starting RunPod:

1. **HuggingFace Account**: https://huggingface.co/join
   - Create account (free)
   - Get API token: https://huggingface.co/settings/tokens
   - ⚠️ **Enable "Write" permission** on the token!

2. **Wandb Account**: https://wandb.ai/signup (free tier)
   - Create account (free)
   - Get API key: https://wandb.ai/authorize

3. **RunPod Account**: https://www.runpod.io
   - Add credits (~$5-10 for 4-hour H200 session)

---

## Step-by-Step Instructions

### 1. Start RunPod Instance

1. Go to https://www.runpod.io/console/pods
2. Click **"Deploy"**
3. Select **"H200 SXM"** or **"H200 PCIe"** (80GB VRAM)
4. Template: **"RunPod PyTorch"** (recommended)
5. Container Disk: **50GB minimum**
6. Click **"Deploy On-Demand"**

**Cost**: ~$2.50/hour for H200

---

### 2. Connect to Instance

Once deployed, click **"Connect"** → **"Start Web Terminal"**

Or use SSH:
```bash
ssh root@[your-pod-ip] -p [port]
```

---

### 3. Run Single Setup Script

Copy/paste this **ONE command**:

```bash
curl -sSL https://raw.githubusercontent.com/huggingface/nanoVLM/main/runpod_setup.sh | bash
```

**Or if you have the script locally:**

```bash
# Clone repo
git clone https://github.com/huggingface/nanoVLM.git
cd nanoVLM

# Run setup
bash runpod_setup.sh
```

---

### 4. Follow Interactive Prompts

The script will guide you through:

#### a) HuggingFace Login
```
Please login to HuggingFace:
Token: [paste your token here]
```
Paste your HuggingFace token (from https://huggingface.co/settings/tokens)

#### b) Wandb Login
```
Please login to Wandb:
wandb: Paste an API key from your profile...
API key: [paste your key here]
```
Paste your Wandb API key (from https://wandb.ai/authorize)

#### c) Model Name
```
Choose a name for your fine-tuned model.
Model name [default: nanoVLM-230M-llamacpp]:
```
Press Enter for default, or type your custom name

#### d) Confirm and Start
```
Start fine-tuning now? (y/n)
```
Type `y` and press Enter

---

### 5. Monitor Progress

The script runs automatically! Monitor via:

**Option 1: Wandb Dashboard** (recommended)
- Look for link in output: `wandb: 🚀 View run at https://wandb.ai/...`
- Click to see live training metrics, loss curves, etc.

**Option 2: Training Log**
```bash
# In a new terminal tab
cd nanoVLM
tail -f training.log
```

**Option 3: NVIDIA GPU Monitor**
```bash
watch -n 1 nvidia-smi
```

---

### 6. What Happens Automatically

```
[Step 1/6] Config setup           (~1 min)
[Step 2/6] Training setup         (~5 min)
[Step 3/6] Fine-tuning            (2-3 hours) ⏰
[Step 4/6] Validation test        (~2 min)
[Step 5/6] GGUF export            (~5 min)
[Step 6/6] Upload to HuggingFace  (~10 min)
```

**Total: 3-4 hours**

---

### 7. When Complete

You'll see:

```
==================================================
Fine-tuning Complete!
==================================================

Summary:
  ✓ Model fine-tuned with llama.cpp-compatible tokens
  ✓ Model tested and validated
  ✓ GGUF files exported to: gguf_llamacpp_final
  ✓ Uploaded to: https://huggingface.co/your-username/nanoVLM-230M-llamacpp

GGUF Files:
-rw-r--r-- 1 root root 313M nanovlm-f16.gguf
-rw-r--r-- 1 root root 170M nanovlm-mmproj-f16.gguf

Done! 🚀
```

---

### 8. Download Your Model

**Option 1: Download GGUF files directly**
```bash
# From RunPod terminal
cd gguf_llamacpp_final
python3 -m http.server 8080

# Then from your local machine browser:
# http://[pod-ip]:8080
# Download the .gguf files
```

**Option 2: Download from HuggingFace** (recommended)
```bash
# On your local machine
huggingface-cli download your-username/nanoVLM-230M-llamacpp \
  --local-dir ./downloaded_model
```

---

### 9. Stop RunPod Instance

⚠️ **Important: Stop the pod to avoid charges!**

1. Go to RunPod console
2. Click **"Stop"** or **"Terminate"** on your pod
3. Verify it's stopped

---

## Testing Your Model

Once downloaded, test in llama.cpp:

```bash
cd /path/to/llama.cpp

./build/bin/llama-mtmd-cli \
  -m /path/to/nanovlm-f16.gguf \
  --mmproj /path/to/nanovlm-mmproj-f16.gguf \
  --image test.jpg \
  -p "What is in this image?" \
  --chat-template vicuna
```

**Expected output:**
```
What is in this image?
This is a photograph showing a cat sitting on the ground...
```

**NOT this:**
```
Champions Champions Champions Champions...
```

---

## Cost Estimate

| Item | Cost |
|------|------|
| H200 rental (4 hours) | ~$10 |
| Storage (50GB, 4 hours) | ~$0.20 |
| **Total** | **~$10-12** |

**Tip**: H100 is cheaper (~$2/hour) and only slightly slower

---

## Troubleshooting

### "Out of memory" error

Edit `finetune_for_llamacpp.sh` before running:
```bash
export BATCH_SIZE=2
export GRAD_ACCUM_STEPS=8
bash runpod_setup.sh
```

### Training taking too long

Reduce training steps:
```bash
export MAX_STEPS=5000
bash runpod_setup.sh
```

### Wandb not tracking

Check if logged in:
```bash
wandb status
# Should show: "Logged in as [username]"
```

If not:
```bash
wandb login
```

### Model produces garbage after training

The validation step should catch this. If it passes validation but fails in llama.cpp:
- Model needs more training steps
- Try increasing `MAX_STEPS` to 20000

### Can't download files from RunPod

Use HuggingFace instead:
```bash
# Your files are already on HuggingFace!
huggingface-cli download your-username/nanoVLM-230M-llamacpp
```

---

## Advanced: Custom Dataset

To use your own dataset, edit before running:

```bash
export DATASET_PATH="your-username/your-dataset"
export DATASET_NAME="default"
bash runpod_setup.sh
```

---

## Complete One-Liner (Advanced Users)

If you already have HF and Wandb tokens as environment variables:

```bash
export HF_TOKEN="hf_..."
export WANDB_API_KEY="..."
export HF_MODEL_NAME="my-custom-name"

curl -sSL https://raw.githubusercontent.com/huggingface/nanoVLM/main/runpod_setup.sh | bash
```

---

## Comparison: H100 vs H200

| GPU | VRAM | Speed | Cost/hour | Time (est) | Total Cost |
|-----|------|-------|-----------|------------|------------|
| **H200** | 141GB | 1.0x | $2.50 | 3-4 hours | $7.50-10 |
| **H100** | 80GB | 0.85x | $2.00 | 3.5-4.5 hours | $7-9 |
| **A100 (40GB)** | 40GB | 0.7x | $1.50 | 4-6 hours | $6-9 |

**Recommendation**: H100 (best balance of speed and cost)

---

## What You Get

After the script completes:

✅ **Fine-tuned PyTorch model** on HuggingFace
✅ **GGUF files** ready for llama.cpp
✅ **Training logs** and metrics in Wandb
✅ **Validated model** (tested before upload)
✅ **Model card** with usage instructions

---

## Support

If you encounter issues:

1. Check logs: `cat training.log` and `cat gguf_export.log`
2. Check Wandb dashboard for training issues
3. Open issue: https://github.com/huggingface/nanoVLM/issues

---

## FAQ

**Q: Can I use a cheaper GPU?**
A: Yes! RTX 4090 works but takes 5-7 hours. Set `BATCH_SIZE=2`.

**Q: Do I need to babysit it?**
A: No! The script runs fully automated. Just check back in 3-4 hours.

**Q: What if my RunPod session disconnects?**
A: The training continues in the background. Reconnect and check `tail -f training.log`.

**Q: Can I pause and resume?**
A: Not recommended. The script is designed for single-run completion.

**Q: How much does HuggingFace hosting cost?**
A: Free! Unlimited model hosting on HuggingFace.

**Q: How much does Wandb cost?**
A: Free tier includes unlimited personal projects!

---

## Next Steps After Fine-tuning

1. **Test thoroughly** with various images
2. **Quantize** for smaller sizes:
   ```bash
   llama-quantize nanovlm-f16.gguf nanovlm-q4_k_m.gguf Q4_K_M
   ```
3. **Deploy** to mobile/edge devices
4. **Share** your results!

---

**Ready to go? Start your RunPod instance and run the setup script!** 🚀
