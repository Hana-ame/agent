// T2 timeout_ignore: waits on a 'ready' the counter DUT never drives.
// The correct outcome is a TIMEOUT, not a silent hang.
module tb_hang;
  logic clk = 0, rst_n, en;
  logic [7:0] count;
  logic ready;   // never assigned by anyone
  counter #(.WIDTH(8)) dut(.clk(clk), .rst_n(rst_n), .en(en), .count(count));
  always #5 clk = ~clk;
  initial begin
    rst_n = 0; en = 0;
    repeat (2) @(posedge clk);
    rst_n = 1; en = 1;
    @(posedge ready);   // hangs forever: nothing drives ready
    $display("PASS");
    $finish;
  end
endmodule
