/** Browser video sources. Each returns { video, start(), stop() }. */

export function webcamSource({ video = document.createElement('video'), facingMode = 'user', width = 640, height = 480 } = {}) {
  let stream = null;
  video.playsInline = true;
  video.muted = true;
  return {
    video,
    async start() {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode, width: { ideal: width }, height: { ideal: height } },
        audio: false,
      });
      video.srcObject = stream;
      await video.play();
    },
    stop() {
      stream?.getTracks().forEach((t) => t.stop());
      stream = null;
      video.srcObject = null;
    },
  };
}

export function fileSource(file, { video = document.createElement('video') } = {}) {
  let url = null;
  video.playsInline = true;
  video.muted = true;
  return {
    video,
    async start() {
      url = URL.createObjectURL(file);
      video.src = url;
      await new Promise((resolve, reject) => {
        video.onloadedmetadata = resolve;
        video.onerror = () => reject(new Error('This video file could not be opened'));
      });
      await video.play();
    },
    stop() {
      video.pause();
      if (url) URL.revokeObjectURL(url);
      url = null;
      video.removeAttribute('src');
      video.load();
    },
  };
}
