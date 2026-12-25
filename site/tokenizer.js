// GPT-2's byte-pair tokenizer. Checked against the original on tests/tokenizer.json.

const PIECES = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+/gu;

// GPT-2 writes each byte as a printable character. This is its table.
function byteTable() {
  const printable = [];
  for (const [from, to] of [[33, 126], [161, 172], [174, 255]]) {
    for (let b = from; b <= to; b++) printable.push(b);
  }
  const table = new Map(printable.map((b) => [b, String.fromCharCode(b)]));
  let next = 256;
  for (let b = 0; b < 256; b++) if (!table.has(b)) table.set(b, String.fromCharCode(next++));
  return table;
}

export class Tokenizer {
  constructor(vocab, merges) {
    this.vocab = new Map(Object.entries(vocab));
    this.words = [];
    for (const [word, id] of this.vocab) this.words[id] = word;
    this.ranks = new Map(
      merges.split("\n").slice(1).filter(Boolean).map((line, i) => [line, i]));
    this.toChar = byteTable();
    this.toByte = new Map([...this.toChar].map(([b, c]) => [c, b]));
    this.cache = new Map();
  }

  mergePiece(piece) {
    if (this.cache.has(piece)) return this.cache.get(piece);
    let parts = [...piece];
    while (parts.length > 1) {
      let best = Infinity;
      let at = -1;
      for (let i = 0; i < parts.length - 1; i++) {
        const rank = this.ranks.get(`${parts[i]} ${parts[i + 1]}`) ?? Infinity;
        if (rank < best) [best, at] = [rank, i];
      }
      if (at < 0) break;
      const pair = [parts[at], parts[at + 1]];
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (parts[i] === pair[0] && parts[i + 1] === pair[1]) {
          merged.push(pair[0] + pair[1]);
          i++;
        } else {
          merged.push(parts[i]);
        }
      }
      parts = merged;
    }
    const ids = parts.map((p) => this.vocab.get(p));
    this.cache.set(piece, ids);
    return ids;
  }

  encode(text) {
    const utf8 = new TextEncoder();
    return (text.match(PIECES) ?? []).flatMap((piece) =>
      this.mergePiece(Array.from(utf8.encode(piece), (b) => this.toChar.get(b)).join("")));
  }

  // Where each token sits in the text: [{ start, end, first, last }], in string
  // positions. Tokens that split one character (common with emoji) share an entry.
  spans(text, ids) {
    const startsAt = new Map(); // byte offset -> string position
    let byte = 0;
    let unit = 0;
    for (const char of text) {
      startsAt.set(byte, unit);
      byte += new TextEncoder().encode(char).length;
      unit += char.length;
    }
    startsAt.set(byte, unit);
    const out = [];
    let from = 0;
    let first = 0;
    let end = 0;
    ids.forEach((id, i) => {
      end += this.words[id].length; // one printable character per byte
      if (!startsAt.has(end)) return;
      out.push({ start: startsAt.get(from), end: startsAt.get(end), first, last: i });
      from = end;
      first = i + 1;
    });
    return out;
  }

  decode(ids) {
    const chars = ids.map((id) => this.words[id] ?? "").join("");
    return new TextDecoder().decode(Uint8Array.from(chars, (c) => this.toByte.get(c)));
  }
}
