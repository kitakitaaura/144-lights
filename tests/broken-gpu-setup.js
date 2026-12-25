// WebGPU claims to work, then fails to give a device.
navigator.gpu.requestAdapter = async () => ({
  info: {}, features: new Set(), limits: {},
  requestDevice: async () => { throw new Error("pretend device failure"); },
});
