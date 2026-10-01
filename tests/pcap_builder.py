import ipaddress
import struct


def _checksum_free_ipv4(src, dst, proto, payload_len_after_ip, ip_id=1, frag=0):
    total_len = 20 + payload_len_after_ip
    header = struct.pack(
        ">BBHHHBBH4s4s", 0x45, 0, total_len, ip_id, frag, 64, proto, 0,
        ipaddress.IPv4Address(src).packed, ipaddress.IPv4Address(dst).packed,
    )
    return header


def tcp_segment(sport, dport, payload_len=0, flags=0x10, header_len=20, seq=1, ack=1):
    offset_byte = (header_len // 4) << 4
    header = struct.pack(">HHIIBBHHH", sport, dport, seq & 0xFFFFFFFF, ack & 0xFFFFFFFF, offset_byte, flags, 65535, 0, 0)
    header += b"\x00" * (header_len - 20)
    return header + b"\x00" * payload_len


def udp_datagram(sport, dport, payload_len=0):
    return struct.pack(">HHHH", sport, dport, 8 + payload_len, 0) + b"\x00" * payload_len


def icmp_message(payload_len=0):
    return struct.pack(">BBHHH", 8, 0, 0, 1, 1) + b"\x00" * payload_len


def ipv4_packet(src, dst, proto, transport, frag=0):
    return _checksum_free_ipv4(src, dst, proto, len(transport), frag=frag) + transport


def ipv6_packet(src, dst, proto, transport):
    header = struct.pack(
        ">IHBB16s16s", 0x60000000, len(transport), proto, 64,
        ipaddress.IPv6Address(src).packed, ipaddress.IPv6Address(dst).packed,
    )
    return header + transport


def ethernet_frame(ip_bytes, ethertype=0x0800, vlan=None, pad_to=0):
    dst_mac = b"\x00\x11\x22\x33\x44\x55"
    src_mac = b"\x66\x77\x88\x99\xaa\xbb"
    if vlan is not None:
        header = dst_mac + src_mac + struct.pack(">HHH", 0x8100, vlan, ethertype)
    else:
        header = dst_mac + src_mac + struct.pack(">H", ethertype)
    frame = header + ip_bytes
    if pad_to and len(frame) < pad_to:
        frame += b"\x00" * (pad_to - len(frame))
    return frame


def sll_frame(ip_bytes, ethertype=0x0800):
    return struct.pack(">HHH8sH", 0, 1, 6, b"\x00" * 8, ethertype) + ip_bytes


def write_pcap(path, packets, linktype=1, endian="<", nanosecond=False, snaplen=65535, truncate=None):
    magic = {
        ("<", False): b"\xd4\xc3\xb2\xa1", (">", False): b"\xa1\xb2\xc3\xd4",
        ("<", True): b"\x4d\x3c\xb2\xa1", (">", True): b"\xa1\xb2\x3c\x4d",
    }[(endian, nanosecond)]
    with open(path, "wb") as f:
        f.write(magic)
        f.write(struct.pack(endian + "HHiIII", 2, 4, 0, 0, snaplen, linktype))
        for ts, data in packets:
            sec = int(ts)
            frac = int(round((ts - sec) * (1e9 if nanosecond else 1e6)))
            captured = data if truncate is None else data[:truncate]
            f.write(struct.pack(endian + "IIII", sec, frac, len(captured), len(data)))
            f.write(captured)


def tcp_flow_packets(client, server, cport, sport, t0, fwd_payloads, bwd_payloads, gap=0.1, close=True):
    packets = []
    t = t0
    events = []
    for i in range(max(len(fwd_payloads), len(bwd_payloads))):
        if i < len(fwd_payloads):
            events.append(("f", fwd_payloads[i]))
        if i < len(bwd_payloads):
            events.append(("b", bwd_payloads[i]))
    for direction, size in events:
        if direction == "f":
            seg = tcp_segment(cport, sport, size)
            ip = ipv4_packet(client, server, 6, seg)
        else:
            seg = tcp_segment(sport, cport, size)
            ip = ipv4_packet(server, client, 6, seg)
        packets.append((t, ethernet_frame(ip)))
        t += gap
    if close:
        packets.append((t, ethernet_frame(ipv4_packet(client, server, 6, tcp_segment(cport, sport, 0, flags=0x11)))))
        t += gap
        packets.append((t, ethernet_frame(ipv4_packet(server, client, 6, tcp_segment(sport, cport, 0, flags=0x11)))))
    return packets


def tcp_handshake_flow(client, server, cport, sport, t0, fwd_payloads=(), bwd_payloads=(), gap=0.05, close=False,
                       client_isn=1000, server_isn=5000, third_ack=True, third_ack_value=None, synack_ack_value=None):
    def pkt(t, src, dst, sp, dp, flags, seq, ack, payload=0):
        return (t, ethernet_frame(ipv4_packet(src, dst, 6, tcp_segment(sp, dp, payload, flags=flags, seq=seq, ack=ack))))

    packets = []
    t = t0
    packets.append(pkt(t, client, server, cport, sport, 0x02, client_isn, 0))
    t += gap
    synack_ack = client_isn + 1 if synack_ack_value is None else synack_ack_value
    packets.append(pkt(t, server, client, sport, cport, 0x12, server_isn, synack_ack))
    t += gap
    if third_ack:
        ack_value = server_isn + 1 if third_ack_value is None else third_ack_value
        packets.append(pkt(t, client, server, cport, sport, 0x10, client_isn + 1, ack_value))
        t += gap
    c_seq, s_seq = client_isn + 1, server_isn + 1
    for i in range(max(len(fwd_payloads), len(bwd_payloads))):
        if i < len(fwd_payloads):
            packets.append(pkt(t, client, server, cport, sport, 0x18, c_seq, s_seq, fwd_payloads[i]))
            c_seq += fwd_payloads[i]
            t += gap
        if i < len(bwd_payloads):
            packets.append(pkt(t, server, client, sport, cport, 0x18, s_seq, c_seq, bwd_payloads[i]))
            s_seq += bwd_payloads[i]
            t += gap
    if close:
        packets.append(pkt(t, client, server, cport, sport, 0x11, c_seq, s_seq))
        t += gap
        packets.append(pkt(t, server, client, sport, cport, 0x11, s_seq, c_seq + 1))
    return packets
