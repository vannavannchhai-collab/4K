import os
import io
import gc
import time
import logging
import threading
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance
from flask import Flask
import telebot
from telebot import types

# ==========================================
# ការកំណត់ Configuration
# ==========================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.environ.get("BOT_TOKEN", "").strip()
PORT = int(os.environ.get("PORT", 10000))
MAX_TELEGRAM_DOC_BYTES = 48 * 1024 * 1024  # 48 MB (Telegram Bot limit is 50 MB)

if not BOT_TOKEN:
    logger.warning("⚠️ BOT_TOKEN មិនទាន់បានកំណត់នៅក្នុង Environment Variables ទេ!")

bot = telebot.TeleBot(BOT_TOKEN, parse_mode="HTML")
app = Flask(__name__)

# រក្សាទុក File ID បណ្តោះអាសន្នសម្រាប់អ្នកប្រើប្រាស់ដែលចុចប៊ូតុងជ្រើសរើស 4K / 8K
pending_images = {}


# ==========================================
# Flask Keep-Alive Server (សម្រាប់ Render Free Tier)
# ==========================================
@app.route("/")
def health_check():
    return "✅ Ultra-Sharp Pure Code 4K/8K Image Upscaler Bot is running 24/7!", 200


def run_flask():
    app.run(host="0.0.0.0", port=PORT, use_reloader=False)


# ==========================================
# មុខងារបម្លែងរូបភាព 4K / 8K ឱ្យច្បាស់បំផុតដោយប្រើកូដសុទ្ធ (Pure OpenCV + Pillow)
# ==========================================
def calculate_target_size(width: int, height: int, target_long_edge: int) -> Tuple[int, int]:
    """គណនាទំហំថ្មីដោយរក្សាសមាមាត្រដើម (Aspect Ratio)។"""
    if width >= height:
        new_w = target_long_edge
        new_h = max(1, int(round(height * (target_long_edge / width))))
    else:
        new_h = target_long_edge
        new_w = max(1, int(round(width * (target_long_edge / height))))
    return new_w, new_h


def unsharp_mask(img: np.ndarray, sigma: float = 1.2, strength: float = 0.75) -> np.ndarray:
    """បង្កើនភាពមុតនៃគែម និងព័ត៌មានលម្អិត (Unsharp Masking)។"""
    blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(img, 1.0 + strength, blurred, -strength, 0)
    del blurred
    return sharpened


def pure_code_enhance_and_upscale(img_bgr: np.ndarray, target_long_edge: int) -> np.ndarray:
    """
    បច្ចេកទេសបង្កើនភាពច្បាស់កម្រិតខ្ពស់បំផុត 4K/8K ដោយកូដសុទ្ធ (មិនប្រើ AI):
    1. កាត់បន្ថយ Noise ស្រាលៗដោយរក្សាគែមឱ្យមុត (Edge-Preserving Bilateral Filter)
    2. បង្កើនព័ត៌មានលម្អិត (Detail Enhance)
    3. ពង្រីកជាដំណាក់កាល (Progressive 2x Upscale + Intermediate Sharpening) រហូតដល់ 4K/8K
    4. កែសម្រួល Contrast លើពន្លឺ (CLAHE on LAB L-channel) ឱ្យរូបភាពដិតច្បាស់
    5. Multi-Scale Unsharp Masking ចុងក្រោយដើម្បីឱ្យគែម និងអក្សរច្បាស់មុតបំផុត
    """
    h, w = img_bgr.shape[:2]

    # ជំហានទី ១៖ កាត់បន្ថយ Noise កម្រិតស្រាល តែរក្សាគែមឱ្យមុត
    if max(w, h) <= 2200:
        current = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=22, sigmaSpace=22)
    else:
        current = img_bgr.copy()

    # ជំហានទី ២៖ បង្កើនព័ត៌មានលម្អិតមុនពង្រីក
    detail = cv2.detailEnhance(current, sigma_s=8, sigma_r=0.10)
    current = cv2.addWeighted(current, 0.50, detail, 0.50, 0)
    del detail
    gc.collect()

    # ជំហានទី ៣៖ ពង្រីកជាដំណាក់កាល 2x ម្តងៗ (Progressive Upscaling) ដើម្បីកុំឱ្យព្រិលគែម
    new_w, new_h = calculate_target_size(w, h, target_long_edge)
    while max(current.shape[1], current.shape[0]) * 2 < target_long_edge and max(current.shape[1], current.shape[0]) <= 2000:
        cur_h, cur_w = current.shape[:2]
        step_img = cv2.resize(current, (cur_w * 2, cur_h * 2), interpolation=cv2.INTER_LANCZOS4)
        del current
        current = unsharp_mask(step_img, sigma=1.0, strength=0.65)
        del step_img
        gc.collect()

    # ពង្រីកជំហានចុងក្រោយទៅ 4K (3840) ឬ 8K (7680)
    upscaled = cv2.resize(current, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    del current
    gc.collect()

    # ជំហានទី ៤៖ កែសម្រួល Contrast លើពន្លឺ (LAB Space) ឱ្យរូបភាពថ្លាច្បាស់
    lab = cv2.cvtColor(upscaled, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.1, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_chan)
    lab_enhanced = cv2.merge((l_enhanced, a_chan, b_chan))
    contrast_img = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    del upscaled, lab, l_chan, a_chan, b_chan, l_enhanced, lab_enhanced
    gc.collect()

    # ជំហានទី ៥៖ Multi-Scale Unsharp Masking ឱ្យច្បាស់មុតបំផុត
    sharpened = unsharp_mask(contrast_img, sigma=1.1, strength=0.85)
    del contrast_img
    gc.collect()

    return sharpened


def process_upscale(image_bytes: bytes, resolution_mode: str) -> Tuple[bytes, str, Tuple[int, int], Tuple[int, int]]:
    """
    ដំណើរការបម្លែងរូបភាពទៅ 4K ឬ 8K ដោយកូដសុទ្ធ។
    ត្រឡប់មកវិញ: (output_bytes, filename_ext, old_size, new_size)
    """
    target_edge = 3840 if resolution_mode == "4k" else 7680

    np_arr = np.frombuffer(image_bytes, np.uint8)
    orig_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if orig_bgr is None:
        raise ValueError("មិនអាចអានឯកសាររូបភាពនេះបានទេ។")

    orig_h, orig_w = orig_bgr.shape[:2]

    final_bgr = pure_code_enhance_and_upscale(orig_bgr, target_edge)
    del orig_bgr
    gc.collect()

    final_h, final_w = final_bgr.shape[:2]

    # បម្លែងទៅជា PIL ដើម្បីកែសម្រួលភាពមុត ពន្លឺ និងពណ៌ចុងក្រោយ
    final_rgb = cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB)
    del final_bgr
    gc.collect()

    pil_img = Image.fromarray(final_rgb)
    del final_rgb
    gc.collect()

    pil_img = ImageEnhance.Sharpness(pil_img).enhance(1.35)
    pil_img = ImageEnhance.Contrast(pil_img).enhance(1.06)
    pil_img = ImageEnhance.Color(pil_img).enhance(1.10)

    out_buf = io.BytesIO()
    if resolution_mode == "4k":
        pil_img.save(out_buf, format="PNG", optimize=True)
        ext = "png"
        if out_buf.tell() > MAX_TELEGRAM_DOC_BYTES:
            out_buf = io.BytesIO()
            pil_img.save(out_buf, format="JPEG", quality=96, subsampling=0)
            ext = "jpg"
    else:
        pil_img.save(out_buf, format="JPEG", quality=96, subsampling=0)
        ext = "jpg"
        if out_buf.tell() > MAX_TELEGRAM_DOC_BYTES:
            out_buf = io.BytesIO()
            pil_img.save(out_buf, format="JPEG", quality=90)

    del pil_img
    gc.collect()

    return out_buf.getvalue(), ext, (orig_w, orig_h), (final_w, final_h)


# ==========================================
# Telegram Bot Handlers
# ==========================================
@bot.message_handler(commands=["start", "help"])
def handle_start(message):
    welcome_text = (
        "👋 <b>សួស្តី! ស្វាគមន៍មកកាន់ Bot បម្លែងរូបភាព 4K / 8K</b>\n\n"
        "ផ្ញើរូបភាពដែលមិនសូវច្បាស់មកកាន់ខ្ញុំ (ជា Photo ឬ File) "
        "រួចជ្រើសរើសកម្រិតភាពច្បាស់ដែលអ្នកចង់បាន៖\n"
        "• ✨ <b>4K UHD</b> (3840px)\n"
        "• 🚀 <b>8K Ultra HD</b> (7680px)\n\n"
        "📌 <i>Bot ដំណើរការដោយកូដសុទ្ធ (Ultra-Sharp OpenCV/Pillow) រហ័សទាន់ចិត្ត ហើយផ្ញើរូបភាពជា File (Document) ដើម្បីរក្សាគុណភាព 100%។</i>"
    )
    bot.reply_to(message, welcome_text)


@bot.message_handler(content_types=["photo", "document"])
def handle_image(message):
    file_id = None

    if message.content_type == "photo":
        file_id = message.photo[-1].file_id
    elif message.content_type == "document":
        mime = message.document.mime_type or ""
        if not mime.startswith("image/"):
            bot.reply_to(message, "⚠️ សូមផ្ញើតែឯកសាររូបភាព (JPG, PNG, WEBP) ប៉ុណ្ណោះ។")
            return
        if message.document.file_size and message.document.file_size > 20 * 1024 * 1024:
            bot.reply_to(message, "⚠️ រូបភាពដើមធំជាង 20MB (លើសកំណត់ Bot API)។ សូមផ្ញើរូបភាពតូចជាង 20MB។")
            return
        file_id = message.document.file_id

    if not file_id:
        return

    key = f"{message.chat.id}_{message.message_id}"
    pending_images[key] = file_id

    if len(pending_images) > 500:
        oldest_key = next(iter(pending_images))
        pending_images.pop(oldest_key, None)

    markup = types.InlineKeyboardMarkup(row_width=2)
    btn_4k = types.InlineKeyboardButton("✨ បម្លែងទៅ 4K (3840px)", callback_data=f"up_4k|{key}")
    btn_8k = types.InlineKeyboardButton("🚀 បម្លែងទៅ 8K (7680px)", callback_data=f"up_8k|{key}")
    markup.add(btn_4k, btn_8k)

    bot.reply_to(
        message,
        "🖼️ <b>ទទួលបានរូបភាពហើយ!</b>\nសូមជ្រើសរើសកម្រិតភាពច្បាស់ខាងក្រោម៖",
        reply_markup=markup,
    )


@bot.callback_query_handler(func=lambda call: call.data.startswith("up_"))
def handle_upscale_callback(call):
    try:
        action, key = call.data.split("|", 1)
        mode = "4k" if action == "up_4k" else "8k"
    except ValueError:
        bot.answer_callback_query(call.id, "❌ ទិន្នន័យមិនត្រឹមត្រូវ!")
        return

    file_id = pending_images.get(key)
    if not file_id:
        bot.answer_callback_query(call.id, "⚠️ រូបភាពនេះផុតកំណត់ហើយ សូមផ្ញើម្តងទៀត។", show_alert=True)
        return

    bot.answer_callback_query(call.id, f"កំពុងបម្លែងទៅ {mode.upper()}...")

    status_msg = bot.edit_message_text(
        chat_id=call.message.chat.id,
        message_id=call.message.message_id,
        text=f"⏳ <b>កំពុងបម្លែងរូបភាពទៅ {mode.upper()}...</b>\nសូមរង់ចាំបន្តិច។",
    )

    try:
        bot.send_chat_action(call.message.chat.id, "upload_document")

        file_info = bot.get_file(file_id)
        downloaded_bytes = bot.download_file(file_info.file_path)

        start_t = time.time()
        out_bytes, ext, old_sz, new_sz = process_upscale(downloaded_bytes, mode)
        elapsed = round(time.time() - start_t, 1)
        size_mb = round(len(out_bytes) / (1024 * 1024), 2)

        filename = f"upscaled_{mode.upper()}_{new_sz[0]}x{new_sz[1]}.{ext}"
        caption = (
            f"✅ <b>បម្លែងទៅ {mode.upper()} រួចរាល់!</b>\n"
            f"📐 ទំហំដើម៖ <code>{old_sz[0]}x{old_sz[1]}</code>\n"
            f"🚀 ទំហំថ្មី៖ <code>{new_sz[0]}x{new_sz[1]}</code>\n"
            f"📦 ទំហំ File៖ <code>{size_mb} MB</code>\n"
            f"⏱️ រយៈពេល៖ <code>{elapsed}s</code>"
        )

        doc_stream = io.BytesIO(out_bytes)
        doc_stream.name = filename

        bot.send_document(
            chat_id=call.message.chat.id,
            document=doc_stream,
            caption=caption,
            reply_to_message_id=call.message.reply_to_message.message_id if call.message.reply_to_message else None,
        )

        bot.delete_message(call.message.chat.id, status_msg.message_id)
        pending_images.pop(key, None)

    except Exception as e:
        logger.error(f"Upscale failed: {e}", exc_info=True)
        bot.edit_message_text(
            chat_id=call.message.chat.id,
            message_id=call.message.message_id,
            text=f"❌ <b>មានបញ្ហាក្នុងការបម្លែងរូបភាព៖</b>\n<code>{str(e)[:200]}</code>",
        )


# ==========================================
# ចាប់ផ្តើមដំណើរការ Bot
# ==========================================
if __name__ == "__main__":
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    logger.info(f"🌐 Flask keep-alive server started on port {PORT}")

    if not BOT_TOKEN:
        logger.error("❌ សូមកំណត់ BOT_TOKEN មុនពេលដំណើរការ Bot!")
    else:
        logger.info("🤖 Ultra-Sharp Pure Code 4K/8K Upscaler Bot is polling...")
        bot.infinity_polling(timeout=60, long_polling_timeout=60)
