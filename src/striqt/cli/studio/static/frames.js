// the decoder of a binary websocket message: a JSON message with its arrays as bytes
//
// The payload is the byte length of the header as a little-endian uint32, the header
// as UTF-8 JSON, zero bytes up to a multiple of 8 bytes, and the bytes of the arrays.
// `buffers` in the header lists the [offset, length] of each array from the first
// array byte. An array in the message is a plotly typed array spec
// ({dtype, shape, bdata}) with an index into `buffers` as its `bdata`. The dtype
// 'f2' is a 16-bit float array, which plotly.js does not read.

const ALIGNMENT = 8;
const utf8 = new TextDecoder('utf-8', { fatal: true });

// Return the message in `buffer` (an ArrayBuffer), with each `bdata` index replaced
// by an ArrayBuffer of that array. Each ArrayBuffer is a copy, because plotly.js
// reads the whole ArrayBuffer of a spec as the array.
export function decodeFrame(buffer) {
    if (buffer.byteLength < 4) {
        throw new Error('the binary message is shorter than its length field');
    }
    const headerLength = new DataView(buffer).getUint32(0, true);
    if (4 + headerLength > buffer.byteLength) {
        throw new Error('the binary message is shorter than its header');
    }
    const msg = JSON.parse(utf8.decode(new Uint8Array(buffer, 4, headerLength)));
    const start = Math.ceil((4 + headerLength) / ALIGNMENT) * ALIGNMENT;
    const arrays = (msg.buffers || []).map(([offset, length]) => {
        if (start + offset + length > buffer.byteLength) {
            throw new Error('the binary message is shorter than its arrays');
        }
        return buffer.slice(start + offset, start + offset + length);
    });
    delete msg.buffers;
    attachArrays(msg, arrays);
    return msg;
}

// the float32 value of each of the 65536 16-bit floats (IEEE 754 binary16), by bits
let float16Values = null;

function buildFloat16Values() {
    const values = new Float32Array(65536);
    for (let bits = 0; bits < 65536; bits++) {
        const sign = bits & 0x8000 ? -1 : 1;
        const exponent = (bits >> 10) & 0x1f;
        const fraction = (bits & 0x3ff) / 1024;
        if (exponent === 0) {
            values[bits] = sign * fraction * 2 ** -14;
        } else if (exponent === 31) {
            values[bits] = fraction ? NaN : sign * Infinity;
        } else {
            values[bits] = sign * (1 + fraction) * 2 ** (exponent - 15);
        }
    }
    return values;
}

// Return an ArrayBuffer of float32 values equal to the little-endian 16-bit floats
// in `buffer`.
export function widenFloat16(buffer) {
    if (buffer.byteLength % 2) {
        throw new Error('a 16-bit float array has an odd byte length');
    }
    float16Values = float16Values || buildFloat16Values();
    const bits = new Uint16Array(buffer);
    const wide = new Float32Array(bits.length);
    for (let i = 0; i < bits.length; i++) {
        wide[i] = float16Values[bits[i]];
    }
    return wide.buffer;
}

// Replace the `bdata` index of every typed array spec under `node`, in place. An
// 'f2' spec becomes an 'f4' spec.
function attachArrays(node, arrays) {
    for (const value of Array.isArray(node) ? node : Object.values(node)) {
        if (value === null || typeof value !== 'object') {
            continue;
        }
        if (typeof value.dtype === 'string' && Number.isInteger(value.bdata)) {
            if (!(value.bdata in arrays)) {
                throw new Error(`the binary message has no array ${value.bdata}`);
            }
            value.bdata = arrays[value.bdata];
            if (value.dtype === 'f2') {
                value.bdata = widenFloat16(value.bdata);
                value.dtype = 'f4';
            }
        } else {
            attachArrays(value, arrays);
        }
    }
}
