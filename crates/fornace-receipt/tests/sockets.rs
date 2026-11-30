//! The socket check on this process. One test, because the count is of the
//! whole process and tests run at the same time.

use std::net::{TcpListener, UdpSocket};
use std::os::unix::net::UnixStream;

use fornace_receipt::sockets::{INTERVAL, Monitor, open_sockets};

#[test]
fn the_monitor_counts_the_sockets_of_the_process() {
    let before = open_sockets().unwrap();

    let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    assert_eq!(open_sockets().unwrap(), before + 1);
    let udp = UdpSocket::bind("127.0.0.1:0").unwrap();
    let unix = UnixStream::pair().unwrap();
    assert_eq!(open_sockets().unwrap(), before + 4);
    drop((tcp, udp, unix));
    assert_eq!(open_sockets().unwrap(), before);

    // Other descriptors do not count.
    let files: Vec<_> = (0..200)
        .map(|_| std::fs::File::open("/dev/null").unwrap())
        .collect();
    assert_eq!(open_sockets().unwrap(), before);
    drop(files);

    let quiet = Monitor::start().unwrap().stop().unwrap();
    assert_eq!(quiet.max_open, before);
    assert!(quiet.counts >= 2);

    // A socket that is open only in the middle.
    let monitor = Monitor::start().unwrap();
    let tcp = TcpListener::bind("127.0.0.1:0").unwrap();
    std::thread::sleep(INTERVAL * 10);
    drop(tcp);
    let busy = monitor.stop().unwrap();
    assert_eq!(busy.max_open, before + 1);
    assert!(busy.counts >= 3);
}
