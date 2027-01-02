#!/bin/sh
# Learns the programs, starts a virtual machine that contains nothing else, and checks what it did.
# Needs qemu-system-x86_64 and: rustup target add x86_64-unknown-none
set -eu
cd "$(dirname "$0")"
(cd .. && cargo build --release --bin tp)
tp=../target/release/tp
for n in add double half odd; do $tp learn ../lessons/$n.json -o lessons/$n.tp; done
$tp learn ../lessons/multiply.json -o lessons/multiply.tp --use lessons/add.tp --use lessons/double.tp --use lessons/half.tp --use lessons/odd.tp
for n in set_bit_3 clear_bit_3 serial_put clock_read fpu_off fpu_on screen_put reset; do $tp learn lessons/$n.json -o lessons/$n.tp; done
cargo build --release
out=target/serial.txt
rm -f $out
# -no-reboot ends the machine when its CPU is reset; otherwise timeout ends it, which is a failure.
timeout 60 qemu-system-x86_64 -kernel target/x86_64-unknown-none/release/bare -m 256 -display none \
    -serial file:$out -no-reboot -rtc base=2031-05-06T07:08:09
cat $out
diff $out expected.txt && echo "As expected."
