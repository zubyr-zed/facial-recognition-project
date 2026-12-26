"use strict";
const el = (id) => document.getElementById(id),
  view = el("view"),
  ctx = view.getContext("2d"),
  player = el("player");
let mode = "image",
  token = 0,
  ws,
  camera,
  url,
  clip,
  raf,
  captures = [],
  buffer,
  controller;
function say(t) {
  el("status").textContent = t;
}
function note(t) {
  el("msg").textContent = t;
  el("msg").classList.toggle("success", t.startsWith("Enrolled"));
}
async function request(path, opts = {}) {
  const r = await fetch(path, opts).catch((e) => {
      if (e.name === "AbortError") throw e;
      el("health").textContent = "Offline";
      el("health").classList.remove("online");
      el("device").hidden = true;
      throw Error("Server unavailable. Restart the local server and reload.");
    }),
    data = await r.json();
  if (!r.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Check the input and try again.",
    );
  return data;
}
async function gallery() {
  const data = await request("/gallery");
  el("count").textContent = data.count;
  el("cut").textContent = data.count
    ? data.count + " / 10 people · Cutoff < " + data.cutoff_exclusive.toFixed(6)
    : "Empty gallery. Detected faces appear as Unknown.";
  el("names").replaceChildren();
  for (const name of data.names) {
    const li = document.createElement("li"),
      remove = document.createElement("button");
    li.textContent = name;
    li.dataset.initial = Array.from(name)[0].toUpperCase();
    remove.setAttribute("aria-label", "Remove " + name);
    remove.textContent = "Remove";
    remove.onclick = async () => {
      if (confirm("Remove " + name + " from this gallery?"))
        try {
          await request("/gallery?name=" + encodeURIComponent(name), {
            method: "DELETE",
          });
          await gallery();
          changed();
        } catch (e) {
          note(e.message);
        }
    };
    li.append(remove);
    el("names").append(li);
  }
}
function changed() {
  if (mode !== "webcam") {
    stop();
    el("media").value = "";
    el("filename").textContent = "";
    say("Gallery changed. Choose a fresh file.");
  }
}
let pending = false,
  timer;
function finishCapture(message) {
  clearTimeout(timer);
  pending = false;
  el("snap").textContent = "Capture " + captures.length + " / 3";
  el("snap").disabled = captures.length >= 3;
  el("undo").disabled = !captures.length;
  el("hint").textContent = message;
  slots();
}
function reset() {
  captures = [];
  finishCapture(
    "Face the camera in even light. Capture waits for one detected face.",
  );
}
el("photos").onchange = () => {
  const add = [...el("photos").files];
  el("photos").value = "";
  if (add.length === 3) captures = [];
  if (add.length + captures.length > 3)
    return note("Remove a photo before adding more.");
  captures.push(...add);
  note("");
  finishCapture("Use one face per photo.");
};
el("retake").onclick = () => {
  reset();
  note("");
};
el("undo").onclick = () => {
  captures.pop();
  finishCapture("Take another view.");
  note("");
};
const jpeg = (c) => new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
el("snap").onclick = () => {
  if (!camera || pending || captures.length >= 3) return;
  pending = true;
  note("");
  el("snap").disabled = true;
  el("snap").textContent = "Checking…";
  el("hint").textContent = "Hold still and look straight ahead.";
  timer = setTimeout(
    () =>
      finishCapture(
        "No usable new view. Your previous shots are kept. Check the light and try again.",
      ),
    4000,
  );
};
function checkShot(data, sent) {
  if (!pending || !data.inferred || !sent) return;
  if (data.faces.length !== 1) {
    el("hint").textContent = data.faces.length
      ? "Multiple faces. Stay alone in view."
      : "No face yet. Move closer and look straight ahead.";
    return;
  }
  const pixels = buffer
    .getContext("2d")
    .getImageData(0, 0, buffer.width, buffer.height).data;
  if (
    captures.some(
      (f) =>
        f.pixels?.length === pixels.length &&
        f.pixels.every((v, i) => v === pixels[i]),
    )
  ) {
    el("hint").textContent = "Same frame. Move slightly.";
    return;
  }
  sent.pixels = pixels;
  el("photos").value = "";
  captures.push(sent);
  finishCapture(
    captures.length === 3
      ? "Three checked photos ready. Press Enrol."
      : "One face detected. Photo saved. Change expression slightly.",
  );
}
el("form").onsubmit = async (ev) => {
  ev.preventDefault();
  const files = captures.length ? captures : [...el("photos").files];
  if (files.length !== 3)
    return note("Choose or capture exactly three photos.");
  const data = new FormData();
  data.set("name", el("name").value);
  files.forEach((f, i) => data.append("photos", f, "photo" + i + ".jpg"));
  el("save").disabled = true;
  try {
    await request("/enrol", { method: "POST", body: data });
    reset();
    el("form").reset();
    changed();
    note("Enrolled. Test with a new frame or photo.");
    await gallery();
  } catch (e) {
    note(e.message);
  } finally {
    el("save").disabled = false;
  }
};
// Canvas and the source have the same aspect ratio. Draw labels in screen pixels
// to keep them readable on both small LFW photos and high-resolution clips.
function overlay(f, sx, sy, width, height, tags) {
  const [a, b, c, d] = f.box,
    x = a * sx,
    y = b * sy,
    x2 = c * sx,
    y2 = d * sy;
  const color = f.name === "Unknown" ? "#ffca2f" : "#63f5c2";
  const corner = Math.min(23, Math.max(4, Math.min(x2 - x, y2 - y) * 0.23));
  ctx.lineJoin = "round";
  ctx.strokeStyle = color + "92";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, x2 - x, y2 - y);
  ctx.beginPath();
  for (const [u, v, dx, dy] of [
    [x, y, 1, 1],
    [x2, y, -1, 1],
    [x, y2, 1, -1],
    [x2, y2, -1, -1],
  ]) {
    ctx.moveTo(u + dx * corner, v);
    ctx.lineTo(u, v);
    ctx.lineTo(u, v + dy * corner);
  }
  ctx.strokeStyle = "#111515b0";
  ctx.lineWidth = 5;
  ctx.stroke();
  ctx.strokeStyle = color;
  ctx.lineWidth = 3;
  ctx.stroke();
  const fs = width < 360 ? 11 : 13;
  ctx.font = "700 " + fs + "px Manrope, sans-serif";
  const name = f.name;
  const value = f.distance == null ? "" : f.distance.toFixed(3);
  const longWidth = ctx.measureText(name).width + 24 + (value ? 54 : 0);
  const showValue =
    !!value && longWidth <= Math.min(width - 4, Math.max(154, (x2 - x) * 1.75));
  const h = fs + 13,
    w = Math.min(
      width - 4,
      showValue ? longWidth : ctx.measureText(name).width + 24,
    );
  const left = Math.max(2, Math.min(x - 1.5, width - w - 2));
  const candidates = [y - h - 6, y2 + 6, y + 4, y - h * 2 - 10, y2 + h + 10];
  const top =
    candidates.find(
      (t) =>
        t >= 1 &&
        t + h <= height - 1 &&
        tags.every(
          (r) =>
            left + w < r.x || left > r.x + r.w || t + h < r.y || t > r.y + r.h,
        ),
    ) ?? Math.max(1, Math.min(height - h - 1, y + 4));
  tags.push({ x: left, y: top, w, h });
  ctx.beginPath();
  ctx.roundRect(left, top, w, h, 5);
  ctx.fillStyle = "#101515ef";
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth = 1;
  ctx.stroke();
  ctx.fillStyle = color;
  ctx.textBaseline = "middle";
  ctx.fillText(name, left + 9, top + h / 2, w - 17 - (showValue ? 52 : 0));
  if (showValue) {
    ctx.fillStyle = "#ffffff";
    ctx.font = "12px DM, monospace";
    ctx.fillText(value, left + w - 45, top + h / 2);
  }
}
function readyActions(active) {
  const target = active ? el("again") : document.querySelector(".stage");
  if (el("actions").parentNode !== target) target.append(el("actions"));
  el("intro").hidden = active;
  el("picktext").textContent =
    (active ? "Change " : "Choose ") + (mode === "video" ? "video" : "image");
}
function paint(source, r, metrics) {
  readyActions(true);
  const scale = Math.min(
    view.clientWidth / r.width,
    view.clientHeight / r.height,
  );
  const width = Math.max(1, r.width * scale),
    height = Math.max(1, r.height * scale);
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(width * ratio),
    h = Math.round(height * ratio);
  if (view.width !== w || view.height !== h) {
    view.width = w;
    view.height = h;
  }
  ctx.setTransform(w / width, 0, 0, h / height, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(source, 0, 0, width, height);
  const tags = [];
  for (const f of r.faces)
    overlay(f, width / r.width, height / r.height, width, height, tags);
  el("total").textContent = r.faces.length;
  el("distance").textContent =
    r.faces.length === 1 && r.faces[0].distance != null
      ? r.faces[0].distance.toFixed(4)
      : "—";
  say(
    r.faces.length === 1
      ? r.faces[0].name
      : r.faces.length
        ? "Multiple faces"
        : r.inferred === false
          ? "No active track"
          : "No face detected",
  );
  el("perf").textContent = metrics;
  let details =
    r.faces.length > 1
      ? r.faces.map(
          (f) =>
            f.name + (f.distance == null ? "" : " " + f.distance.toFixed(4)),
        )
      : [];
  if (r.frame !== undefined) {
    if (clip) details.push(clip.source_fps.toFixed(1) + " source FPS");
    details.push(
      "Frame " + r.frame,
      r.inferred ? "Inferred" : "Tracked from " + r.source_frame,
    );
  }
  el("details").textContent = details.join(" · ");
}
function stop() {
  if (lastPhoto) {
    lastPhoto[0].close();
    lastPhoto = null;
  }
  token++;
  el("standby").textContent = "Standby";
  controller?.abort();
  cancelAnimationFrame(raf);
  if (ws) {
    ws.onclose = null;
    ws.close();
    ws = null;
  }
  camera?.getTracks().forEach((t) => t.stop());
  camera = null;
  buffer = null;
  player.pause();
  player.srcObject = null;
  player.removeAttribute("src");
  player.load();
  if (url) URL.revokeObjectURL(url);
  url = null;
  clip = null;
  view.width = 300;
  readyActions(false);
  el("distance").textContent = "—";
  el("usecam").hidden = false;
  el("perf").textContent = "—";
  el("total").textContent = "—";
  el("details").textContent = "";
  el("play").hidden = el("seek").hidden = el("snapline").hidden = true;
  el("camera").textContent = "Start camera";
  finishCapture("Face the camera in even light.");
}
function switchTo(next) {
  stop();
  mode = next;
  el("media").value = "";
  document
    .querySelectorAll("[data-mode]")
    .forEach((b) =>
      b.setAttribute("aria-pressed", String(mode === b.dataset.mode)),
    );
  el("pick").hidden = el("filename").hidden = mode === "webcam";
  el("speedlabel").textContent = mode === "video" ? "Throughput" : "Latency";
  el("filename").textContent = "";
  readyActions(false);
  el("formats").textContent = {
    image: "JPEG or PNG · Up to 10 MiB",
    video: "MP4 · Up to 100 MiB and 3,600 frames",
    webcam: "Camera access is requested only when you start.",
  }[mode];
  el("camera").hidden = mode !== "webcam";
  el("interval").hidden = mode === "image";
  el("media").accept = mode === "image" ? "image/jpeg,image/png" : "video/mp4";
  el("empty").textContent = {
    image: "Drop an image here",
    video: "Drop a video here",
    webcam: "Camera is off",
  }[mode];
  say("Ready");
}
document
  .querySelectorAll("[data-mode]")
  .forEach((b) => (b.onclick = () => switchTo(b.dataset.mode)));
function showFrame() {
  if (!clip || player.readyState < 2) return;
  const ms = player.currentTime * 1000,
    frames = clip.frames;
  let a = 0,
    b = frames.length;
  while (b - a > 1) {
    const mid = (a + b) >> 1;
    if (frames[mid].time_ms <= ms) a = mid;
    else b = mid;
  }
  paint(player, frames[a], clip.processing_fps.toFixed(1) + " FPS");
  el("seek").value = player.currentTime;
  el("play").textContent = player.paused ? "Play" : "Pause";
}
function loop() {
  showFrame();
  if (!player.paused && clip) raf = requestAnimationFrame(loop);
}
player.onseeked = player.onpause = player.onended = showFrame;
el("seek").oninput = () => {
  player.currentTime = Number(el("seek").value);
};
el("play").onclick = async () => {
  if (player.paused) {
    await player.play();
    cancelAnimationFrame(raf);
    loop();
  } else player.pause();
};
async function analyse() {
  const file = el("media").files[0];
  if (!file) return;
  stop();
  const id = token;
  const data = new FormData();
  data.append("file", file);
  controller = new AbortController();
  el("filename").textContent = file.name;
  say("Analysing…");
  el("standby").textContent = "Processing";
  try {
    const result = await request(
      "/recognize/" + mode + "?stride=" + el("stride").value,
      { method: "POST", body: data, signal: controller.signal },
    );
    if (id !== token) return;
    if (mode === "image") {
      const img = await createImageBitmap(file);
      if (id === token) {
        lastPhoto = [img, result, result.latency_ms + " ms"];
        paint(...lastPhoto);
      } else img.close();
    } else {
      url = URL.createObjectURL(file);
      await new Promise((resolve, reject) => {
        player.onloadeddata = resolve;
        player.onerror = () =>
          reject(Error("Browser cannot play this MP4. Try H.264."));
        player.src = url;
      });
      if (id !== token) return;
      clip = result;
      el("seek").max = player.duration;
      el("play").hidden = el("seek").hidden = false;
      showFrame();
    }
  } catch (e) {
    if (id === token) {
      say(e.message);
      el("media").value = "";
    }
  } finally {
    if (id === token) el("standby").textContent = "Standby";
  }
}
el("media").onchange = analyse;
let lastPhoto;
new ResizeObserver(() => {
  if (clip) showFrame();
  else if (lastPhoto) paint(...lastPhoto);
}).observe(view);
async function live() {
  stop();
  const id = token;
  el("camera").textContent = "Stop camera";
  say("Waiting for camera permission…");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: 640, height: 480 },
      audio: false,
    });
    if (id !== token) {
      stream.getTracks().forEach((t) => t.stop());
      return;
    }
    camera = stream;
    player.srcObject = stream;
    await player.play();
    if (id !== token) return;
    buffer = document.createElement("canvas");
    buffer.width = player.videoWidth;
    buffer.height = player.videoHeight;
    const socket = new WebSocket(
      "ws://" + location.host + "/ws/webcam?stride=" + el("stride").value,
    );
    ws = socket;
    let sent;
    async function send() {
      if (id !== token) return;
      buffer.getContext("2d").drawImage(player, 0, 0);
      const blob = await jpeg(buffer);
      if (id === token && socket.readyState === 1 && blob) {
        sent = blob;
        socket.send(blob);
      }
    }
    socket.onopen = send;
    socket.onmessage = (event) => {
      if (id !== token) return;
      const data = JSON.parse(event.data);
      if (data.detail) {
        stop();
        say(data.detail);
        return;
      }
      checkShot(data, sent);
      paint(buffer, data, data.latency_ms + " ms");
      el("snapline").hidden = false;
      el("usecam").hidden = true;
      raf = requestAnimationFrame(send);
    };
    socket.onclose = () => {
      if (id === token) {
        stop();
        say("Camera connection closed. Check the server.");
      }
    };
  } catch (e) {
    if (id === token) {
      stop();
      say(
        "Camera unavailable. Check permissions and close other camera apps. " +
          e.message,
      );
    }
  }
}
el("camera").onclick = () => {
  if (el("camera").textContent === "Stop camera") {
    stop();
    say("Camera stopped");
  } else live();
};
el("stride").onchange = () => {
  if (mode === "video") analyse();
  else if (camera) live();
};
window.addEventListener("pagehide", stop);
let previews = [];
function slots() {
  previews.forEach((v) => URL.revokeObjectURL(v));
  previews = [];
  el("amount").textContent = captures.length + " / 3";
  el("retake").hidden = !captures.length;
  el("slots").replaceChildren();
  for (let i = 0; i < 3; i++) {
    const file = captures[i],
      b = document.createElement("button");
    b.type = "button";
    b.title = (file ? "Remove" : "Add") + " photo " + (i + 1);
    b.setAttribute("aria-label", b.title);
    if (file) {
      const img = new Image();
      img.alt = "View " + (i + 1);
      img.src = URL.createObjectURL(file);
      previews.push(img.src);
      const x = document.createElement("span");
      x.textContent = "×";
      b.append(img, x);
      b.onclick = () => {
        captures.splice(i, 1);
        finishCapture("Add a replacement view.");
        note("");
      };
    } else {
      b.textContent = "+";
      b.onclick = () => el("photos").click();
    }
    el("slots").append(b);
  }
}
el("browse").onclick = () => el("photos").click();
el("pick").onclick = () => el("media").click();
function theme(dark) {
  document.documentElement.classList.toggle("dark", dark);
  const btn = el("theme");
  btn.querySelector("use").setAttribute("href", dark ? "#sun" : "#moon");
  btn.title = dark ? "Use light mode" : "Use dark mode";
  btn.setAttribute("aria-label", btn.title);
  try {
    localStorage.setItem("zed-mode", dark ? "dark" : "light");
  } catch {}
}
try {
  theme(localStorage.getItem("zed-mode") === "dark");
} catch {}
el("theme").onclick = () =>
  theme(!document.documentElement.classList.contains("dark"));
function people(list) {
  el("gallerytab").setAttribute("aria-pressed", String(list));
  el("enroltab").setAttribute("aria-pressed", String(!list));
  el("gallerypane").hidden = !list;
  el("enrolpane").hidden = list;
  note("");
  if (list) gallery().catch((e) => note(e.message));
}
el("gallerytab").onclick = () => people(true);
el("enroltab").onclick = () => people(false);
el("usecam").onclick = () => {
  switchTo("webcam");
  live();
};
el("full").hidden = !document.fullscreenEnabled;
el("full").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el("workspace").requestFullscreen();
  } catch {
    say("Full screen unavailable");
  }
};
el("guide").onclick = () => el("help").showModal();
el("close").onclick = () => el("help").close();
const stage = document.querySelector(".stage");
stage.ondragover = (e) => {
  e.preventDefault();
  if (mode !== "webcam") stage.classList.add("drag");
};
stage.ondragleave = () => stage.classList.remove("drag");
stage.ondrop = (e) => {
  stage.classList.remove("drag");
  e.preventDefault();
  if (mode === "webcam") return;
  if (e.dataTransfer.files.length !== 1) return say("Drop one file at a time.");
  el("media").files = e.dataTransfer.files;
  analyse();
};
reset();
request("/health")
  .then((r) => {
    el("health").textContent = "Model online";
    el("health").classList.add("online");
    el("device").hidden = false;
    el("device").textContent = r.device.toUpperCase();
    el("epoch").textContent = "Epoch " + r.epoch;
    return gallery();
  })
  .catch(() => {
    el("health").textContent = "Offline";
    el("health").classList.remove("online");
    el("device").hidden = true;
    say("Check the local server and reload.");
  });
