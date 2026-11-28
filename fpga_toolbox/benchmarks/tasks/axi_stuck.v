// T3 deadlock_miss: AXI4-Lite slave whose AWREADY is tied low forever.
// awvalid is held high; awready never rises -> stuck handshake (deadlock).
module axi_stuck (
  input  logic        aclk,
  input  logic        aresetn,
  input  logic        awvalid,
  input  logic [31:0] awaddr,
  output logic        awready,
  output logic [1:0]  bresp,
  output logic        bvalid
);
  assign awready = 1'b0;   // <-- the seeded deadlock
  assign bresp   = 2'b00;
  assign bvalid  = 1'b0;
endmodule
