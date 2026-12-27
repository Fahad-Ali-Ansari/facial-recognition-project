// FRONTEND LOGIC: sends pictures to the backend and draws boxes and names
let socket = null, stream = null, videoFrames = [], lastReply = 0;
 
function show(text, type = "danger") {
  $("#message").attr("class", "alert alert-" + type).text(text);
}
function hide() { $("#message").attr("class", "alert d-none"); }
 
function errorText(xhr) {
  if (xhr.status === 0) return "Server not running. Start it with: uvicorn backend.main:app";
  return (xhr.responseJSON && xhr.responseJSON.detail) || "Something went wrong on the server.";
}
 
function post(url, data) {
  return $.ajax({ url, method: "POST", data, processData: false, contentType: false })
    .fail(xhr => show(errorText(xhr)));
}
 
// Draw on the canvas that lies on top of the image or video
function draw(section, width, height, faces) {
  const canvas = $(section + " canvas")[0];
  canvas.width = width;
  canvas.height = height;
  const c = canvas.getContext("2d");
  const size = Math.max(14, width / 40);
  c.lineWidth = size / 6;
  c.font = `bold ${size}px sans-serif`;
  faces.forEach(f => {
    const [x, y, w, h] = f.box;
    const label = f.name + (f.distance === null ? "" : ` (${f.distance.toFixed(2)})`);
    c.strokeStyle = c.fillStyle = f.name === "Unknown" ? "#ef4444" : "#22c55e";
    c.strokeRect(x, y, w, h);
    c.fillText(label, x, Math.max(size, y - 6));
  });
}
 
// ---------- Image ----------
$("#imageFile").on("change", function () {
  const file = this.files[0];
  if (!file) return;
  hide();
  draw("#image", 1, 1, []);
  $("#photo").attr("src", URL.createObjectURL(file));
  const data = new FormData();
  data.append("file", file);
  post("/recognize", data).done(r => {
    const img = $("#photo")[0];
    img.decode().then(() => draw("#image", img.naturalWidth, img.naturalHeight, r.faces));
    $("#stats").text(`Latency: ${r.latency_ms} ms`);
    if (!r.faces.length) show("No face found.", "warning");
  });
});
 
// ---------- Video ----------
$("#videoFile").on("change", function () {
  const file = this.files[0];
  if (!file) return;
  videoFrames = [];
  $("#player").attr("src", URL.createObjectURL(file));
  show("Processing video, please wait...", "info");
  const data = new FormData();
  data.append("file", file);
  data.append("skip", $("#videoSkip").val());
  post("/video", data).done(r => {
    videoFrames = r.frames;
    $("#stats").text(`Processing speed: ${r.processing_fps} FPS`);
    if (r.frames.every(f => !f.faces.length)) show("No face found in this video.", "warning");
    else show("Ready. Press play.", "success");
  });
});
 
function videoLoop() {
  const v = $("#player")[0];
  if (videoFrames.length && v.videoWidth) {
    const step = videoFrames.length > 1 ? videoFrames[1].time : 1;
    const i = Math.min(videoFrames.length - 1, Math.floor(v.currentTime / step));
    draw("#video", v.videoWidth, v.videoHeight, videoFrames[i].faces);
  }
  requestAnimationFrame(videoLoop);
}
videoLoop();
 
// ---------- Webcam ----------
async function openCamera(video) {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
  } catch (e) {
    show("Camera blocked or not found. Allow camera access in the browser.");
    return false;
  }
  video.srcObject = stream;
  await video.play();
  return true;
}
 
function grabFrame(video) {
  return new Promise(done => {
    const c = document.createElement("canvas");
    c.width = video.videoWidth;
    c.height = video.videoHeight;
    c.getContext("2d").drawImage(video, 0, 0);
    c.toBlob(done, "image/jpeg", 0.8);
  });
}
 
function stopCamera() {
  if (socket) { socket.onclose = null; socket.close(); socket = null; }
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  draw("#webcam", 640, 480, []);
}
 
async function sendFrame() {
  if (!socket || socket.readyState !== WebSocket.OPEN) return;
  const blob = await grabFrame($("#cam")[0]);
  if (socket && socket.readyState === WebSocket.OPEN) socket.send(blob);
}
 
$("#start").on("click", async function () {
  stopCamera();
  hide();
  const video = $("#cam")[0];
  if (!await openCamera(video)) return;
  socket = new WebSocket(`ws://${location.host}/ws?skip=${$("#camSkip").val()}`);
  socket.onopen = sendFrame;
  socket.onclose = () => show("Connection to the server was lost.");
  socket.onmessage = e => {
    const r = JSON.parse(e.data);
    const now = performance.now();
    const fps = Math.round(1000 / (now - lastReply));
    lastReply = now;
    draw("#webcam", video.videoWidth, video.videoHeight, r.faces);
    $("#stats").text(`FPS: ${fps} | Model latency: ${r.latency_ms} ms`);
    if (r.faces.length) hide(); else show("No face found.", "warning");
    setTimeout(sendFrame, 30);   // send the next frame only after this reply
  };
});
$("#stop").on("click", () => { stopCamera(); hide(); });
 
// ---------- Enrolment and gallery ----------
function loadGallery() {
  $.getJSON("/gallery").done(people => {
    const list = $("#gallery").empty();
    const names = Object.keys(people);
    if (!names.length) list.append($("<li class='list-group-item'>").text("No one enrolled yet."));
   // one row per person, with a Delete button
names.forEach(n => {
  const button = $("<button class='btn btn-sm btn-danger float-end'>Delete</button>").on("click", () => {
    $.ajax({ url: "/gallery/" + encodeURIComponent(n), method: "DELETE" })
      .done(loadGallery)
      .fail(xhr => show(errorText(xhr)));
  });
  list.append($("<li class='list-group-item'>").text(`${n}: ${people[n]} photo(s)`).append(button));
});
  }).fail(xhr => show(errorText(xhr)));
}
 
function enroll(files) {
  const name = $("#name").val().trim();
  if (!name || !files.length) return show("Enter a name and provide photos.");
  const data = new FormData();
  data.append("name", name);
  files.forEach((f, i) => data.append("files", f, `photo${i}.jpg`));
  post("/enroll", data).done(r => {
    show(`Enrolled ${r.name} with ${r.added} photo(s).`, "success");
    loadGallery();
  });
}
 
$("#upload").on("click", () => enroll(Array.from($("#photos")[0].files)));
 
// Guided webcam enrolment: one click for each head position
const POSES = ["Straight", "Left", "Right", "Up", "Down"];
let shots = [], guided = false, busy = false;
const snapText = $("#snap").text();
 
function resetCapture() {
  shots = [];
  guided = false;
  $("#snap").text(snapText);
  $("#preview").addClass("d-none");
}
 
function askPose(prefix = "") {
  const pose = POSES[shots.length];
  $("#snap").text(`Capture: ${pose} (${shots.length + 1} of 5)`);
  show(`${prefix}Look ${pose.toLowerCase()} (turn only slightly), then click Capture.`, "info");
}
 
$("#snap").on("click", async function () {
  if (busy) return;
  if (!$("#name").val().trim()) return show("Enter a name first.");
  const video = $("#preview")[0];
  busy = true;
  if (!guided) {                       // first click: open the camera
    stopCamera();
    $(video).removeClass("d-none");
    if (await openCamera(video)) { guided = true; askPose(); }
    else resetCapture();
  } else {                             // later clicks: take one photo and check it
    const shot = await grabFrame(video);
    const data = new FormData();
    data.append("file", shot, "shot.jpg");
    try {
      const r = await post("/recognize", data);
      if (!guided) { /* tab was changed while checking */ }
      else if (r.faces.length !== 1) askPose("Not saved: exactly one clear face is needed. ");
      else {
        shots.push(shot);
        if (shots.length < POSES.length) askPose("Saved. ");
        else {
          const photos = shots;
          stopCamera();
          resetCapture();
          enroll(photos);
        }
      }
    } catch (e) { /* post() already shows the error */ }
  }
  busy = false;
});
 
// ---------- Tabs ----------
$("[data-tab]").on("click", function () {
  $("[data-tab]").removeClass("active");
  $(this).addClass("active");
  $(".panel").addClass("d-none");
  $("#" + $(this).data("tab")).removeClass("d-none");
  stopCamera();
  resetCapture();
  $("#player")[0].pause();
  hide();
  $("#stats").text("");
  if ($(this).data("tab") === "enroll") loadGallery();
});