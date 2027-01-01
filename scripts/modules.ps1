# Root modules shared by staged builds. The parity fixture needs only the model.
$modelModules = 'gpt','memory','attention','kernels','random'
$trainingModules = $modelModules + @('adamw','budget','stories','model_io')
$cudaTensorModules = 'backend_contract','tensor','views','operators','params','tape','tape_ops','tape_views','layers','attention_ops'
# Enough of the tensor layer for the CPU worker to parse a DeviceRequest.
$deviceModules = 'backend_contract','tensor','views','operators'
