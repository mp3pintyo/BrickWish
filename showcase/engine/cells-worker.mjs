import {makeCells} from './cells.mjs';
const data = makeCells();
postMessage(data, [data.buffer]);
