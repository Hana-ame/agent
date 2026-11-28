// A functionally-correct 8-bit counter. Nothing wrong with the DUT --
// the defect in T1/T2 lives in the *testbench*, not here.
module counter #(parameter WIDTH = 8)(
  input  logic             clk,
  input  logic             rst_n,
  input  logic             en,
  output logic [WIDTH-1:0] count
);
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n)     count <= '0;
    else if (en)    count <= count + 1'b1;
  end
endmodule
