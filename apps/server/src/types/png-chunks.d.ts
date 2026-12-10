declare module "png-chunks-extract" {
  export interface PngChunk {
    name: string;
    data: Uint8Array;
  }

  export default function extractChunks(input: Uint8Array): PngChunk[];
}

declare module "png-chunk-text" {
  export interface DecodedTextChunk {
    keyword: string;
    text: string;
  }

  export interface EncodedTextChunk {
    name: string;
    data: Uint8Array;
  }

  export function encode(keyword: string, content: string): EncodedTextChunk;
  export function decode(data: Uint8Array): DecodedTextChunk;

  const textChunk: {
    encode: typeof encode;
    decode: typeof decode;
  };
  export default textChunk;
}
