; Seis bloques en tres pilas; el objetivo es una única torre.
(define (problem bloques-6)
  (:domain blocksworld)
  (:objects a b c d e f - block)
  (:init (ontable a) (on b a) (on c b)
         (ontable d) (on e d)
         (ontable f)
         (clear c) (clear e) (clear f) (handempty))
  (:goal (and (on f e) (on e d) (on d c) (on c b) (on b a))))
