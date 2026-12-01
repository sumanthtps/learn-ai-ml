export const FIELDS = ['id', 'title', 'author', 'isbn', 'publishedDate', 'price'] as const;
export type Field = (typeof FIELDS)[number];
export type Style = 'rest' | 'graphql' | 'grpc-full' | 'grpc-slim';

export const STYLES: {id: Style; label: string}[] = [
  {id: 'rest', label: 'REST: GET /books/1'},
  {id: 'graphql', label: 'GraphQL: POST /graphql'},
  {id: 'grpc-full', label: 'gRPC: GetBook (full Book message)'},
  {id: 'grpc-slim', label: 'gRPC: a message with only the wanted fields'},
];

export const BOOK: Record<Field, string | number> = {
  id: 1,
  title: 'To Kill a Mockingbird',
  author: 'Harper Lee',
  isbn: '978-0-06-112008-4',
  publishedDate: '1960-07-11',
  price: 799,
};

const DATE_HEADER = 'Mon, 30 Nov 2026 18:55:28 GMT';
const GRPC_FIRST_UP = 383;
const GRPC_FIRST_DOWN_BASE = 248;
const GRPC_REPEAT_UP = 59;
const GRPC_REPEAT_DOWN_BASE = 81;

export function utf8Len(text: string): number {
  return new TextEncoder().encode(text).length;
}

export function varintLen(value: number): number {
  let n = 1;
  let v = Math.floor(value);
  while (v >= 128) {
    v = Math.floor(v / 128);
    n += 1;
  }
  return n;
}

export function orderedFields(selected: Field[]): Field[] {
  return FIELDS.filter((f) => selected.includes(f));
}

export function protoMessageBytes(fields: Field[], extra = 0): number {
  let sum = orderedFields(fields).reduce((acc, f) => {
    const value = BOOK[f];
    if (typeof value === 'number') return acc + 1 + varintLen(value);
    const len = utf8Len(value);
    return acc + 1 + varintLen(len) + len;
  }, 0);
  for (let i = 1; i <= extra; i++) {
    const tag = varintLen((FIRST_EXTRA_NUMBER + i - 1) * 8 + 2);
    sum += tag + varintLen(utf8Len(EXTRA_VALUE)) + utf8Len(EXTRA_VALUE);
  }
  return sum;
}

export const EXTRA_VALUE = 'xxxxxxxx';
export const FIRST_EXTRA_NUMBER = 7;

export function extraName(i: number): string {
  return `meta_${i}`;
}

export function jsonCompact(fields: Field[], extra = 0): string {
  const parts = orderedFields(fields).map((f) => `${JSON.stringify(f)}:${JSON.stringify(BOOK[f])}`);
  for (let i = 1; i <= extra; i++) parts.push(`${JSON.stringify(extraName(i))}:${JSON.stringify(EXTRA_VALUE)}`);
  return `{${parts.join(',')}}`;
}

export function jsonSpaced(fields: Field[]): string {
  const parts = orderedFields(fields).map((f) => `${JSON.stringify(f)}: ${JSON.stringify(BOOK[f])}`);
  return `{${parts.join(', ')}}`;
}

export function restRequest(): string {
  return 'GET /books/1 HTTP/1.1\r\nHost: localhost:8000\r\nAccept: application/json\r\n\r\n';
}

export function responseHead(bodyBytes: number): string {
  return `HTTP/1.1 200 OK\r\ndate: ${DATE_HEADER}\r\nserver: uvicorn\r\ncontent-length: ${bodyBytes}\r\ncontent-type: application/json\r\n\r\n`;
}

export function restBody(extra = 0): string {
  return jsonCompact([...FIELDS], extra);
}

export function graphqlQuery(fields: Field[]): string {
  return `{ book(id: 1) { ${orderedFields(fields).join(' ')} } }`;
}

export function graphqlRequestBody(fields: Field[]): string {
  return `{"query":${JSON.stringify(graphqlQuery(fields))}}`;
}

export function graphqlRequest(fields: Field[]): string {
  const body = graphqlRequestBody(fields);
  return `POST /graphql HTTP/1.1\r\nHost: localhost:8001\r\nContent-Type: application/json\r\nContent-Length: ${utf8Len(body)}\r\n\r\n${body}`;
}

export function graphqlBody(fields: Field[]): string {
  return `{"data": {"book": ${jsonSpaced(fields)}}}`;
}

export type WireCost = {
  style: Style;
  firstUp: number;
  firstDown: number;
  repeatUp: number;
  repeatDown: number;
  fieldsDelivered: number;
  fieldsWanted: number;
  overFetched: number;
  bodyBytes: number;
};

export function wireCost(style: Style, wanted: Field[], extra = 0): WireCost {
  const k = orderedFields(wanted).length;
  if (style === 'rest') {
    const body = restBody(extra);
    const down = utf8Len(responseHead(utf8Len(body))) + utf8Len(body);
    const up = utf8Len(restRequest());
    return {style, firstUp: up, firstDown: down, repeatUp: up, repeatDown: down, fieldsDelivered: FIELDS.length + extra, fieldsWanted: k, overFetched: FIELDS.length + extra - k, bodyBytes: utf8Len(body)};
  }
  if (style === 'graphql') {
    const body = graphqlBody(wanted);
    const down = utf8Len(responseHead(utf8Len(body))) + utf8Len(body);
    const up = utf8Len(graphqlRequest(wanted));
    return {style, firstUp: up, firstDown: down, repeatUp: up, repeatDown: down, fieldsDelivered: k, fieldsWanted: k, overFetched: 0, bodyBytes: utf8Len(body)};
  }
  const full = style === 'grpc-full';
  const delivered = full ? [...FIELDS] : orderedFields(wanted);
  const extraSent = full ? extra : 0;
  const msg = protoMessageBytes(delivered, extraSent);
  return {
    style,
    firstUp: GRPC_FIRST_UP,
    firstDown: GRPC_FIRST_DOWN_BASE + msg,
    repeatUp: GRPC_REPEAT_UP,
    repeatDown: GRPC_REPEAT_DOWN_BASE + msg,
    fieldsDelivered: delivered.length + extraSent,
    fieldsWanted: k,
    overFetched: delivered.length + extraSent - k,
    bodyBytes: msg,
  };
}

export type Totals = {
  totalUp: number;
  totalDown: number;
  total: number;
  roundTrips: number;
  connections: number;
  perCall: number;
};

export function totals(cost: WireCost, calls: number, reuse: boolean): Totals {
  const totalUp = reuse ? cost.firstUp + (calls - 1) * cost.repeatUp : calls * cost.firstUp;
  const totalDown = reuse ? cost.firstDown + (calls - 1) * cost.repeatDown : calls * cost.firstDown;
  const connections = reuse ? 1 : calls;
  const total = totalUp + totalDown;
  return {totalUp, totalDown, total, roundTrips: calls + connections, connections, perCall: Math.round((total / calls) * 10) / 10};
}
