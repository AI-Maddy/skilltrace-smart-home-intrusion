"""Emulated vendor clouds and the impact sink, inside the run's 'cloud' namespace (198.18.0.0/15 test addresses).

TCP 443: read a message, answer 200-800 bytes. TCP 80: minimal HTTP (POST /upload is read and acknowledged,
GET /bytes/N streams N bytes at about 400 kB/s). UDP 53/123: short reply. UDP 9: discard (impact sink)."""
import asyncio, os, random


async def tls_like(r, w):
    try:
        await asyncio.wait_for(r.read(4096), 5)
        w.write(os.urandom(random.randint(200, 800))); await w.drain()
    except Exception:
        pass
    w.close()


async def http(r, w):
    try:
        head = await asyncio.wait_for(r.readuntil(b'\r\n\r\n'), 10)
        line = head.split(b'\r\n')[0].decode(errors='replace').split()
        n = 0
        for h in head.split(b'\r\n'):
            if h.lower().startswith(b'content-length:'):
                n = int(h.split(b':')[1])
        if n:
            await asyncio.wait_for(r.readexactly(n), 60)
        if len(line) > 1 and line[1].startswith('/bytes/'):
            k = int(line[1].split('/')[2]); w.write(f'HTTP/1.1 200 OK\r\nContent-Length: {k}\r\n\r\n'.encode())
            while k > 0:
                c = min(k, 40000); w.write(os.urandom(c)); await w.drain(); k -= c
                await asyncio.sleep(0.1)
        else:
            w.write(b'HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok')
        await w.drain()
    except Exception:
        pass
    w.close()


class U(asyncio.DatagramProtocol):
    def __init__(self, reply):
        self.reply = reply

    def connection_made(self, tr):
        self.tr = tr

    def datagram_received(self, data, addr):
        if self.reply:
            self.tr.sendto(os.urandom(random.randint(48, 200)), addr)


async def main():
    await asyncio.start_server(tls_like, '0.0.0.0', 443, backlog=256)
    await asyncio.start_server(http, '0.0.0.0', 80, backlog=256)
    loop = asyncio.get_running_loop()
    for p, rep in ((53, True), (123, True), (9, False)):
        await loop.create_datagram_endpoint(lambda rep=rep: U(rep), local_addr=('0.0.0.0', p))
    await asyncio.Event().wait()

asyncio.run(main())
