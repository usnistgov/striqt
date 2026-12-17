// the decoder of a binary websocket message: a JSON message with its arrays as bytes
//
// The payload is the byte length of the header as a little-endian uint32, the header
// as UTF-8 JSON, zero bytes up to a multiple of 8 bytes, and the bytes of the arrays.
// `buffers` in the header lists the [offset, length] of each array from the first
// array byte. An array in the message is a plotly typed array spec
// ({dtype, shape, bdata}) with an index into `buffers` as its `bdata`.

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

// replace the `bdata` index of every typed array spec under `node`, in place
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
        } else {
            attachArrays(value, arrays);
        }
    }
}
