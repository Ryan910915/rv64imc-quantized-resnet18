.section .rodata.nn_blobs,"a",@progbits
.balign 64
.global nn_model_blob
nn_model_blob:
.incbin "block_blob.bin"
