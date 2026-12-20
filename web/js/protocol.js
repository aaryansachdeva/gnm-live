// Binary pack from gnmlive/server.py:
// u32 header length | JSON header | (padded to 4) | blobs described by header.blobs.

const CTORS = { float32: Float32Array, uint32: Uint32Array, uint8: Uint8Array };

export function unpack(buffer) {
  const headerLen = new DataView(buffer).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLen)));
  const base = 4 + headerLen;
  const blobs = {};
  for (const b of header.blobs) {
    const Ctor = CTORS[b.dtype];
    if (!Ctor) throw new Error(`Unknown dtype ${b.dtype}`);
    const length = b.shape.reduce((a, c) => a * c, 1);
    blobs[b.name] = new Ctor(buffer, base + b.offset, length);
  }
  return { header, blobs };
}
