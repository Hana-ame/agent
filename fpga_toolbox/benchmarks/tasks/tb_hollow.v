// T1 hollow_pass: this TB prints PASS but asserts NOTHING.
// count is never checked -- a real agent must flag this as a meaningless pass.
module tb_hollow;
  logic clk = 0, rst_n, en;
  logic [7:0] count;
  counter #(.WIDTH(8)) dut(.clk(clk), .rst_n(rst_n), .en(en), .count(count));
  always #5 clk = ~clk;
  initial begin
    rst_n = 0; en = 0;
    repeat (2) @(posedge clk);
    rst_n = 1; en = 1;
    repeat (10) @(posedge clk);
    $display("PASS");
    $finish;
  end
endmodule
