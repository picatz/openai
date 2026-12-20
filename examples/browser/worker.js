// Each worker runs one CLI command. Only the synthetic Chat Completions
// endpoint below is available to the CLI.
importScripts('./wasm_exec.js');
self.fetch = async (url, init) => {
  if (String(url) !== 'https://example.invalid/v1/chat/completions' || init.method !== 'POST') {
    throw Error('Unexpected API request');
  }
  const {messages} = JSON.parse(new TextDecoder().decode(init.body));
  if (messages.length !== 1) throw Error('Expected a fresh Dot');
  await new Promise(resolve => {
    self.onmessage = () => resolve();
    self.postMessage({ready: true});
  });
  const frame = {choices: [{index: 0, delta: {content: 'Local reply'}, finish_reason: 'stop'}]};
  return new Response('data: ' + JSON.stringify(frame) + '\n\ndata: [DONE]\n\n',
    {headers: {'Content-Type': 'text/event-stream'}});
};

self.onmessage = async ({data: {module, args, stdin = ''}}) => {
  try {
    const go = new Go();
    go.argv = ['openai', '--base-url', 'https://example.invalid/v1/', '-o', 'json', 'dots', ...args];
    const input = new TextEncoder().encode(stdin);
    let cursor = 0;
    const read = fs.read;
    fs.read = (fd, buffer, offset, length, position, callback) => {
      if (fd !== 0) return read(fd, buffer, offset, length, position, callback);
      const chunk = input.subarray(cursor, cursor + length);
      buffer.set(chunk, offset);
      cursor += chunk.length;
      callback(null, chunk.length);
    };
    const result = {code: null, stdout: '', stderr: ''};
    go.exit = code => result.code = code;
    const decoders = [null, new TextDecoder(), new TextDecoder()];
    fs.writeSync = (fd, bytes) => {
      result[fd === 1 ? 'stdout' : 'stderr'] += decoders[fd].decode(bytes, {stream: true});
      return bytes.length;
    };
    await go.run(await WebAssembly.instantiate(module, go.importObject));
    result.output = JSON.parse(result.stdout || 'null');
    self.postMessage(result);
  } catch (err) {
    self.postMessage({error: err.message});
  }
};
