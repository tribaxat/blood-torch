param($d)
$r=Import-Csv "$d/windows.csv"
foreach($m in "False","True"){ $x=$r|?{$_.recompute -eq $m}; "{0}: compute mean {1:N2} range {2}-{3}; wall mean {4:N2}" -f $m,($x|measure {[double]$_.compute_ms_per_step} -Average).Average,($x|measure {[double]$_.compute_ms_per_step} -Minimum).Minimum,($x|measure {[double]$_.compute_ms_per_step} -Maximum).Maximum,($x|measure {[double]$_.wall_ms_per_step} -Average).Average}
function M($f,$k){ ($r|?{$_.recompute -eq $f}|measure {[double]$_.$k} -Average).Average }
"ratio compute {0:N4} wall {1:N4}" -f ((M 'True' 'compute_ms_per_step')/(M 'False' 'compute_ms_per_step')),((M 'True' 'wall_ms_per_step')/(M 'False' 'wall_ms_per_step'))
function L($f){ Get-Content $f | select -Skip 2 | %{ ($_|ConvertFrom-Json).loss } }
$a=L "$d/process-1-recompute-False.jsonl";$b=L "$d/process-2-recompute-True.jsonl";$c=L "$d/process-4-recompute-False.jsonl";$e=L "$d/process-3-recompute-True.jsonl"
$a.Count
0,1,2,3,4,9,19,29,44,64|%{ "step {0}: plain {1} {2} recompute {3} {4}" -f ($_+1),$a[$_],$c[$_],$b[$_],$e[$_] }
