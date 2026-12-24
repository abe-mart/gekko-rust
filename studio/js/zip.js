// A ZIP archive without compression, from [{ name, text }] (PKWARE APPNOTE 6.3, sections 4.3 and 4.4).

const TABLE = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n;
});
const crc32 = (bytes) => ~bytes.reduce((c, b) => TABLE[(c ^ b) & 255] ^ (c >>> 8), -1) >>> 0;

export function zip(files, date = new Date()) {
  const le = (value, size) => Array.from({ length: size }, (_, i) => (value >>> (8 * i)) & 255);
  const time = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const day = ((date.getFullYear() - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const parts = [];
  const central = [];
  let offset = 0;
  for (const f of files) {
    const name = new TextEncoder().encode(f.name);
    const data = new TextEncoder().encode(f.text);
    // Version needed, UTF-8 names, stored, time, date, checksum, two sizes, name length, no extra field.
    const common = [...le(20, 2), ...le(0x800, 2), ...le(0, 2), ...le(time, 2), ...le(day, 2), ...le(crc32(data), 4), ...le(data.length, 4), ...le(data.length, 4), ...le(name.length, 2), ...le(0, 2)];
    const local = Uint8Array.from([...le(0x04034b50, 4), ...common, ...name]);
    parts.push(local, data);
    central.push(Uint8Array.from([...le(0x02014b50, 4), ...le(20, 2), ...common, ...le(0, 2), ...le(0, 2), ...le(0, 2), ...le(0, 4), ...le(offset, 4), ...name]));
    offset += local.length + data.length;
  }
  const size = central.reduce((s, c) => s + c.length, 0);
  const end = Uint8Array.from([...le(0x06054b50, 4), ...le(0, 4), ...le(files.length, 2), ...le(files.length, 2), ...le(size, 4), ...le(offset, 4), ...le(0, 2)]);
  return new Blob([...parts, ...central, end], { type: 'application/zip' });
}
