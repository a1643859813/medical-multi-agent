// Development-only viewport for reviewing the same responsive UI on a desktop.
import "./phone-preview.css";

document.title = "知脉 · 手机尺寸预览";
const frame = document.createElement("iframe");
frame.title = "知脉手机端";
frame.src = "/?phone=content";
const root = document.getElementById("root")!;
root.append(frame);
