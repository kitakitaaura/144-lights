// WebGPU starts fine, but the device reports so few storage buffers that the first run fails.
const requestDevice = GPUAdapter.prototype.requestDevice;
GPUAdapter.prototype.requestDevice = async function (options) {
  const device = await requestDevice.call(this, options);
  const limits = {};
  for (const key in device.limits) limits[key] = device.limits[key];
  Object.defineProperty(device, "limits", { value: { ...limits, maxStorageBuffersPerShaderStage: 2 } });
  return device;
};
